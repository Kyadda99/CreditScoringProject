"""LSTM experiments beside the served model: depth and a hyperparameter search.

`cs-tune-text --stage depth` trains a one-layer and a two-layer LSTM on the
full split. `--stage search` runs an Optuna study on a stratified subsample
and refits the best setting on the full split. No stage writes a model
bundle, so the served LSTM is never replaced.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlflow
import optuna
import pandas as pd
import torch

from config import DESCRIPTIONS_PATH, MLFLOW_TRACKING_URI, NN_REPORT_DIR
from nn.device import SEED
from nn.text_data import MIN_CLASS_COUNT, load_descriptions, split_frame
from nn.text_training import (
    MAX_EPOCHS,
    TEXT_EXPERIMENT_NAME,
    LSTMConfig,
    label_classes,
    train_lstm,
)
from nn.training import EpochRecord, plot_history_overlay

logger = logging.getLogger(__name__)

# One epoch on the full split takes about 50 s on the GPU; 30% of the texts
# keeps a 12-trial study near half an hour.
SEARCH_FRACTION = 0.3
DEPTHS = (1, 2)
DEFAULT_REPORT_DIR = NN_REPORT_DIR / "lstm_search"
DEPTH_TABLE = "lstm_depth.csv"
DEPTH_CURVES = "lstm_depth_curves.png"
STAGES = ("depth", "search", "all")

# A small study: TPE samples the first 10 trials at random, so 2 are guided;
# enough for the importance plot to rank three parameters.
N_TRIALS = 12
# The full-split LSTM stopped at epoch 11; a trial needs no more.
SEARCH_EPOCHS = 12
# Pruning compares against finished trials, so the first few always complete.
STARTUP_TRIALS = 4
# Validation macro-F1 is noisy in the first epochs; judge a trial after three.
WARMUP_EPOCHS = 3
# Around the served 128 units: half, same, double.
HIDDEN_CHOICES = (64, 128, 256)
# The served 0.4 sits inside the range.
DROPOUT_RANGE = (0.2, 0.5)
# Adam's usual 1e-3, a factor of about three each way.
LR_RANGE = (3e-4, 3e-3)
STUDY_NAME = "lstm"
STORAGE_FILE = "optuna/lstm.db"
SEARCH_PREFIX = "lstm"


def search_splits(
    splits: dict[str, pd.DataFrame],
    fraction: float = SEARCH_FRACTION,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Return a seeded, per-class `fraction` of the training and validation texts.

    The test texts are left out. Every class keeps at least one row in each
    part, so the search sees every label.
    """

    def sample(frame: pd.DataFrame) -> pd.DataFrame:
        parts = [
            group.sample(n=max(1, round(len(group) * fraction)), random_state=seed)
            for _, group in frame.groupby("label", sort=True)
        ]
        return pd.concat(parts).sort_index().reset_index(drop=True)

    return {name: sample(splits[name]) for name in ("train", "val")}


def run_depth(
    splits: dict[str, pd.DataFrame],
    classes: list[str],
    *,
    report_dir: Path,
    track: bool,
    epochs: int,
    device: torch.device | None,
) -> dict[int, dict[str, Any]]:
    """Train one LSTM per depth in `DEPTHS`, otherwise identical, on the full split.

    Writes `lstm_depth.csv` and `lstm_depth_curves.png` to `report_dir`;
    with tracking they are also attached to the last depth's MLflow run.

    Returns:
        `{depth: train_lstm result}`.
    """
    results: dict[int, dict[str, Any]] = {}
    rows = []
    for depth in DEPTHS:
        started = time.perf_counter()
        result = train_lstm(
            splits,
            classes,
            output=None,
            report_dir=report_dir,
            track=track,
            epochs=epochs,
            device=device,
            config=LSTMConfig(num_layers=depth),
            run_name=f"lstm_depth_{depth}",
        )
        results[depth] = result
        rows.append(
            {
                "depth": depth,
                "parameters": result["n_parameters"],
                "best_epoch": result["best_epoch"],
                "epochs_run": result["epochs_run"],
                "best_val_macro_f1": result["best_val_macro_f1"],
                "test_macro_f1": result["metrics"]["test_macro_f1"],
                "test_accuracy": result["metrics"]["test_accuracy"],
                "seconds": time.perf_counter() - started,
            }
        )
    report_dir.mkdir(parents=True, exist_ok=True)
    table_path = report_dir / DEPTH_TABLE
    pd.DataFrame(rows).to_csv(table_path, index=False)
    curves = plot_history_overlay(
        {f"{d} layer(s)": r["history"] for d, r in results.items()},
        report_dir / DEPTH_CURVES,
        best_epochs={f"{d} layer(s)": r["best_epoch"] for d, r in results.items()},
    )
    last_run = results[DEPTHS[-1]]["run_id"]
    if track and last_run is not None:
        client = mlflow.MlflowClient()
        for path in (table_path, curves):
            client.log_artifact(last_run, str(path))
    logger.info("Depth comparison:\n%s", pd.DataFrame(rows).to_string(index=False))
    return results


def suggest_config(trial: optuna.Trial) -> LSTMConfig:
    """Draw a one-layer configuration from the search space."""
    return LSTMConfig(
        hidden_dim=trial.suggest_categorical("hidden_dim", HIDDEN_CHOICES),
        num_layers=1,
        dropout=trial.suggest_float("dropout", *DROPOUT_RANGE),
        learning_rate=trial.suggest_float("learning_rate", *LR_RANGE, log=True),
    )


def make_objective(
    search: dict[str, pd.DataFrame],
    classes: list[str],
    *,
    report_dir: Path,
    epochs: int,
    device: torch.device | None,
) -> Callable[[optuna.Trial], float]:
    """Return an objective: validation macro-F1 at the epoch early stopping keeps.

    Every epoch's validation macro-F1 is reported to the pruner.
    """

    def objective(trial: optuna.Trial) -> float:
        def report(record: EpochRecord) -> None:
            trial.report(record.val_metric, record.epoch - 1)
            if trial.should_prune():
                raise optuna.TrialPruned()

        result = train_lstm(
            # train_lstm scores a test split; the search has none, so it gets
            # the validation texts again and that score is discarded.
            search | {"test": search["val"]},
            classes,
            output=None,
            report_dir=report_dir / "trials",
            track=False,
            epochs=epochs,
            device=device,
            config=suggest_config(trial),
            run_name=f"trial_{trial.number}",
            on_epoch=report,
        )
        return float(result["best_val_macro_f1"])

    return objective


def run_search(
    splits: dict[str, pd.DataFrame],
    classes: list[str],
    *,
    report_dir: Path,
    track: bool,
    trials: int = N_TRIALS,
    epochs: int = MAX_EPOCHS,
    search_epochs: int = SEARCH_EPOCHS,
    device: torch.device | None,
) -> dict[str, Any]:
    """Search on `search_splits`, then refit the best setting on the full split.

    Writes the study (SQLite), `lstm_trials.csv`, `lstm_best_params.json` and,
    with at least two completed trials, the Optuna plots to `report_dir`.

    Returns:
        `{"study", "best_params", "refit"}`; `refit` is a `train_lstm` result.
    """
    from report_plots import plot_optuna
    from tune import make_study

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / STORAGE_FILE).parent.mkdir(parents=True, exist_ok=True)
    study = make_study(
        storage=f"sqlite:///{(report_dir / STORAGE_FILE).as_posix()}",
        study_name=STUDY_NAME,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=STARTUP_TRIALS, n_warmup_steps=WARMUP_EPOCHS
        ),
    )
    search = search_splits(splits)
    study.optimize(
        make_objective(
            search,
            classes,
            report_dir=report_dir,
            epochs=search_epochs,
            device=device,
        ),
        n_trials=trials,
    )
    trials_path = report_dir / "lstm_trials.csv"
    study.trials_dataframe().to_csv(trials_path, index=False)
    params_path = report_dir / "lstm_best_params.json"
    params_path.write_text(
        json.dumps(
            {
                "params": study.best_params,
                "best_val_macro_f1": study.best_value,
                "rows_train": len(search["train"]),
                "rows_val": len(search["val"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    states = pd.Series([t.state.name for t in study.trials]).value_counts()
    artifacts = [trials_path, params_path]
    if states.get("COMPLETE", 0) >= 2:
        artifacts += plot_optuna(study, report_dir, SEARCH_PREFIX)
    else:
        logger.warning("Fewer than two completed trials; Optuna plots skipped.")
    if track:
        with mlflow.start_run(run_name="lstm_search"):
            mlflow.log_params(study.best_params)
            mlflow.log_metric("best_val_macro_f1", study.best_value)
            mlflow.log_metrics(
                {f"trials_{k.lower()}": float(v) for k, v in states.items()}
            )
            for path in artifacts:
                mlflow.log_artifact(str(path))

    best = LSTMConfig(num_layers=1, **study.best_params)
    refit = train_lstm(
        splits,
        classes,
        output=None,
        report_dir=report_dir,
        track=track,
        epochs=epochs,
        device=device,
        config=best,
        run_name="lstm_tuned",
    )
    logger.info("Best %s; refit %s", study.best_params, refit["metrics"])
    return {"study": study, "best_params": study.best_params, "refit": refit}


def build_parser() -> argparse.ArgumentParser:
    """CLI for `cs-tune-text`."""
    parser = argparse.ArgumentParser(
        description="LSTM depth comparison and hyperparameter search."
    )
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--data", type=Path, default=DESCRIPTIONS_PATH)
    parser.add_argument("--min-class-count", type=int, default=MIN_CLASS_COUNT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--epochs",
        type=int,
        default=MAX_EPOCHS,
        help="Upper bound for the depth runs and the refit.",
    )
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda.")
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record the runs in MLflow; --no-track skips it.",
    )
    return parser


def cli() -> None:
    """Entry point for `uv run cs-tune-text`."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", force=True
    )
    args = build_parser().parse_args()
    if args.track:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(TEXT_EXPERIMENT_NAME)
    device = torch.device(args.device) if args.device else None
    splits = split_frame(
        load_descriptions(args.data, min_class_count=args.min_class_count)
    )
    classes = label_classes(splits["train"])
    if args.stage in ("depth", "all"):
        run_depth(
            splits,
            classes,
            report_dir=args.report_dir,
            track=args.track,
            epochs=args.epochs,
            device=device,
        )
    if args.stage in ("search", "all"):
        run_search(
            splits,
            classes,
            report_dir=args.report_dir,
            track=args.track,
            trials=args.trials,
            epochs=args.epochs,
            device=device,
        )
