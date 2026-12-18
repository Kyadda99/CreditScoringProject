# Credit Scoring

Predicts the probability that a loan applicant will default, and serves that
prediction over HTTP. The project runs end to end: data analysis, model
training and selection, an object-oriented training pipeline orchestrated with
Prefect, a FastAPI service with a Redis cache, Docker and docker-compose, a
local Kubernetes cluster, and CI/CD to Google Cloud Run.

Two neural networks sit beside the scoring model: a CNN that classifies
loan-application document images and an LSTM that predicts the loan purpose
from the applicant's own description. They are served by a separate job
service and never touch `/score`. See [Neural networks](#neural-networks).

It is the final project of the Kodolamacz (Sages) "Inzynier AI" course. The
aim, per the course brief, is to work through every stage, not to build the
best possible model.

## Try it live

The service runs on Cloud Run:
<https://credit-scoring-api-150613394923.europe-central2.run.app>

```bash
curl https://credit-scoring-api-150613394923.europe-central2.run.app/health
# {"status":"ok"}

curl -X POST https://credit-scoring-api-150613394923.europe-central2.run.app/score \
  -H 'Content-Type: application/json' \
  -d '{"AMT_INCOME_TOTAL": 202500.0, "AMT_CREDIT": 406597.5, "AMT_ANNUITY": 24700.5, "DAYS_BIRTH": -9461, "DAYS_EMPLOYED": -637, "CODE_GENDER": "M", "NAME_CONTRACT_TYPE": "Cash loans"}'
# {"probability":0.14004893600940704,"decision":true,"threshold":0.08375253528356552}
```

- `decision: true` means "flag as a likely default": the probability is at or
  above the model's threshold.
- Every field is optional. Send the columns you have and the fitted pipeline
  imputes the rest. Unknown fields, `Infinity` and out-of-range flags are
  rejected with `422`.
- `POST /score/batch` takes `{"applications": [...]}` with up to 100 items.
- The API is versioned: `/v1/score` and `/v1/score/batch` answer exactly as
  `/score` and `/score/batch`, which stay unchanged. `/health` has no version.
- The interactive OpenAPI page is at
  [`/docs`](https://credit-scoring-api-150613394923.europe-central2.run.app/docs).
- **The first call after a quiet period takes about 7–12 s.** The service
  scales to zero and has to start a container and load the model. Calls after
  that take well under a second.
- Responses carry `x-cache: BYPASS` on Cloud Run, which has no Redis. In
  compose and on Kubernetes (or locally with `CS_REDIS_URL` set) they carry
  `MISS` or `HIT`.

## Problem and data

- **Dataset:** Kaggle [Home Credit Default
  Risk](https://www.kaggle.com/competitions/home-credit-default-risk),
  `application_train.csv` only: 307,511 applications × 122 columns.
- **Target:** `TARGET = 1` means the client defaulted. Only **8.07%** did, so a
  model that never predicts a default is 91.9% accurate and useless. The
  metrics that matter here are ROC-AUC, PR-AUC and recall on defaults.
- The data is downloaded programmatically and never committed. A contract test
  pins its shape, column names and types.

## Results

Same stratified 80/20 split throughout (`random_state=42`, 61,502 test rows,
4,965 defaulters). Every model below went through one protocol: the same five
seeded folds on the training split, and each model scored on the test set at
its own out-of-fold threshold, chosen by the same cost rule (a missed default
costs 10x a false alarm).

| Model | Threshold | ROC-AUC | PR-AUC | Recall | Precision | Expected cost |
|---|---|---|---|---|---|---|
| **XGBoost, defaults (served)** | **0.084** | **0.7684** | **0.2626** | **0.674** | **0.176** | **31,892** |
| XGBoost, defaults, class weights | 0.467 | 0.7677 | 0.2611 | 0.704 | 0.170 | 31,809 |
| XGBoost, Optuna-tuned | 0.520 | 0.7663 | 0.2583 | 0.661 | 0.179 | 31,901 |
| Logistic regression, tuned (elastic-net) | 0.085 | 0.7499 | 0.2363 | 0.658 | 0.166 | 33,390 |
| Logistic regression, 0-fill + flags, grouping, tuned | 0.093 | 0.7499 | 0.2356 | 0.621 | 0.175 | 33,392 |
| Logistic regression, production pipeline | 0.530 | 0.7512 | 0.2355 | 0.635 | 0.172 | 33,252 |
| Logistic regression, Box-Cox + significance selection | 0.527 | 0.7476 | 0.2290 | 0.639 | 0.167 | 33,730 |

- **Tuned logistic regression does not keep up with XGBoost.** Mean vs
  0-fill-plus-flag imputation, one-hot vs default-rate grouping of categories,
  Box-Cox / Yeo-Johnson, dropping insignificant variables (Wald test) and
  tuning C, the L1/L2 mix and the class weight were each measured: none
  improved LR by more than 0.001 PR-AUC, variable selection cost 0.005, and
  the helpful ones stacked in one pipeline score the same as each alone.
  The best LR stays 0.026 PR-AUC behind, at about 5% higher expected cost.
- **Tuning moved neither model.** Grid search, random search and Optuna over
  the same LR space, data, folds and 20-candidate budget agree within 0.00002
  in cross-validated PR-AUC. 30 Optuna trials for XGBoost did not beat its
  defaults. A quality gate plus an incumbent comparison keeps a worse model
  out of production, so the served model is unchanged.
- **Why the gap.** Permutation importance of the served model puts two
  external scores first, then the loan amounts (annuity, credit, goods
  price), the third external score and age. The amounts and age act through
  thresholds and combinations (down payment, term) that trees split on
  directly; in the LR, age gets a coefficient near zero and the amounts only
  moderate linear effects.
- **The threshold sets the operating point.** At its own threshold every model
  lands at recall 0.63-0.70 and precision 0.17-0.18. Scored at 0.5, the same
  XGBoost catches 3% of defaulters.
- The default grid compares three algorithms x three imbalance strategies.
  SMOTE lost to class weights on every algorithm. Class weights moved the
  operating point, not the ranking.
- Ten engineered features (debt-to-income, credit term, bureau inquiry total,
  the recent share of bureau inquiries, external-score mean and others) are
  computed inside the pipeline, so the API accepts raw columns. Every result
  in this README, including the regression, classical and MLP tables, was
  trained with the first nine; `BUREAU_INQUIRY_RECENT_SHARE` was added later,
  and the served model keeps its own feature list until it is retrained.

Every variant, the ROC and precision-recall curves and the importance table
are logged to the MLflow experiment `credit-scoring-lr-rework` by
`uv run cs-final-compare`. The LR search table and Optuna plots come from
`uv run cs-tune-lr` (same experiment), the XGBoost Optuna plots from
`uv run cs-tune --no-promote` (experiment `credit-scoring-optuna`).

### Regression and cross-validation

A second task on the same data: predicting the loan annuity (`AMT_ANNUITY`)
from the application, on its own unstratified 80/20 split (61,499 test rows).
The annuity, the two engineered features computed from it and the default
label are removed from the inputs. The same feature engineering and
preprocessing run with a Box-Cox / Yeo-Johnson transform.

| Model | Target | R2 | RMSE | MAE |
|---|---|---|---|---|
| Linear regression | raw | 0.666 | 8,423 | 5,683 |
| Linear regression | log | 0.647 | 8,656 | 5,744 |
| Ridge (alpha 1, cross-validated) | log | 0.647 | 8,655 | 5,744 |
| Lasso (alpha 1e-5, lowest in grid) | log | 0.647 | 8,654 | 5,744 |

- With 246k rows the penalties do not improve the score (train-test R2 gap
  0.01). They change the coefficients: credit amount and goods price
  correlate at 0.987, least squares gives them opposite signs (-0.50 /
  +0.51), and a stronger Ridge penalty gives both the same positive weight
  (`regression_ridge_path.csv`).
- Residuals fan out as the annuity grows and the largest annuities are
  under-predicted; the loan term, absent from the data, is the likely cause.
- KFold vs StratifiedKFold on the production LR: on a 5,000-row subsample
  KFold folds hold 6.7% to 9.9% defaulters against 8.0-8.1% stratified; on
  the full split the drift is 0.2 points and scores do not change. The
  classifier uses stratified folds; the regression uses KFold, as a
  continuous target has no class to stratify on.

`uv run cs-regress` and `uv run cs-cv-compare` log the tables and figures to
the MLflow experiment `credit-scoring-ml-outcomes`.

### More classical models

kNN, a single decision tree and bagging are registered strategies next to
the three above. A retrain runs only LR, random forest and XGBoost; the
others are selected explicitly, e.g.
`uv run cs-train --models knn,decision_tree,bagging --no-register`.

| Model | OOF PR-AUC | Test PR-AUC | Expected cost | Fit (s) | Predict (s) |
|---|---|---|---|---|---|
| Bagging, 50 full-feature trees, no depth limit | 0.2258 | 0.2372 | 33,151 | 117 | 2.26 |
| Random forest, 200 trees, depth 12 | 0.2251 | 0.2337 | 33,098 | 30 | 0.62 |
| Decision tree, depth 8 | 0.1989 | 0.2053 | 34,661 | 12 | 0.33 |

Same split, folds and per-model threshold as the main results table; times
from `classical_tree_comparison.csv` (they vary by run, the ratios hold).
kNN (k = 51, 50k stored rows) scores 0.1868 OOF PR-AUC under the same
protocol and is the only model slower to predict (7 s) than to fit (3 s).

- One tree loses about 0.03 PR-AUC to either ensemble. Bagging and the
  forest tie on quality, but the forest, whose trees stop at depth 12 and
  sample columns at each split, fits four times faster and predicts 3.7
  times faster.
- Validation curves (25% stratified subsample, five folds): forest depth
  beyond 12 keeps raising the training score (0.44 to 0.60) while the
  validation score stays at 0.22, and bagging gains 0.004 from 50 to 100
  trees for twice the fit time. Using all cores (8 physical) fits the forest
  pipeline 4.3x faster than one.
- The tree search picks gini, depth 8, leaf size 100; unlimited depth is the
  worst setting. The kNN search prefers distance weighting and very large k
  (best 801, the largest tried and still rising slowly): with 8% defaulters
  a small neighbourhood gives probabilities too coarse to rank.

`uv run cs-classical` writes the searches, curves, timings and the tree
table to `models/reports/` and the MLflow experiment
`credit-scoring-ml-outcomes`; `cs-final-compare` scores the four reference
rows with every other model.

## Architecture

```mermaid
flowchart LR
    K[Kaggle CSV] -->|cs-download| F
    subgraph F[Prefect training flow]
        DL[DataLoader] --> PP[Preprocessor] --> MT[ModelTrainer]
    end
    MT -->|quality gate| R[(MLflow registry<br/>@production)]
    R -->|cs-export| B[pipeline.joblib bundle]
    B --> GCS[(GCS bucket)]
    GCS --> CR[Cloud Run<br/>FastAPI + Predictor]
    B --> DC[docker-compose<br/>api + Redis]
    B --> KD[kind cluster<br/>Kustomize dev/prod, HPA, Ingress, Redis]
    subgraph GH[GitHub Actions]
        CI[CI: lint + tests + coverage, audit, image build,<br/>compose integration, kind + Locust] --> CD[CD: WIF login, tagged revision,<br/>smoke test, move traffic, rollback]
    end
    CD --> CR
```

- **Training side.** `DataLoader`, `Preprocessor`, `ModelTrainer` with a
  Strategy registry for the estimator and the imbalance handling. Prefect owns
  execution order, retries and result caching. MLflow owns runs and the
  registry.
- **Serving side.** A FastAPI app loads one exported bundle at startup and
  never imports MLflow. It has async endpoints, request-ID and timing
  middleware, one JSON event per request on stdout, and a Redis cache keyed on
  the payload and the model version.
- **The image is model-free.** The model arrives on a volume: a named volume
  in compose, `hostPath` on kind, a Cloud Storage mount on Cloud Run.
  `deploy/model-version` selects which registry version serves.

## Environments and promotion

| Environment | What runs there | What reaches it | When |
|---|---|---|---|
| `dev` | An ephemeral kind cluster in CI: the `dev` overlay, the synthetic model, a smoke test and a Locust gate | Every push to `main` or `phase-*`, and every pull request to `main` | After the lint, unit-test and image-build jobs pass |
| `prod` overlay | The Kubernetes `prod` overlay, rendered and checked by the manifest tests | Applied by hand ([`deploy/RUNBOOK.md`](deploy/RUNBOOK.md)); no pipeline deploys it | On request |
| `production` | Cloud Run, the live service | Only the tip of `main`, after the whole CI run is green, the blocking dependency audit included | Automatically, through the GitHub environment `production`, which accepts deployments from `main` only |

A production deploy runs in this order: a tagged revision with no traffic, a
smoke test of that revision, the traffic move, a smoke test of the public URL.
If the last one fails, CD rolls traffic back to the revisions that served
before the move. The manual command is in the runbook.

The model is promoted separately from the code. A version gets the
`@production` alias in the MLflow registry. `uv run cs-publish-model`, on the
machine that holds the registry and with the gcloud CLI signed in, exports
that version, uploads it to `gs://<bucket>/<version>/pipeline.joblib` (never
over an object with other bytes) and writes the version to
`deploy/model-version`, which is then committed. CD refuses to deploy a
version whose bundle is not in the bucket.

## Run it locally

Requires [uv](https://docs.astral.sh/uv/). Docker is needed for compose and
kind.

```bash
uv sync                      # restore the environment from uv.lock
uv run python verify_env.py  # library versions, GPU, whether the data is present
uv run cs-download           # download application_train.csv into data/raw/
```

`uv run cs-download` needs Kaggle credentials (`~/.kaggle/kaggle.json`, or the
variables in `.env.example`) **and** the [competition
rules](https://www.kaggle.com/competitions/home-credit-default-risk/rules)
accepted in a browser. Without the second, the API returns 403 even with valid
keys.

**Train and serve**

```bash
uv run cs-train       # Prefect flow: 3x3 model grid, champion, threshold, gate, registry
uv run cs-tune        # optional: Optuna search for the champion family (--no-promote: search only)
uv run cs-compare     # optional: LR variants and other families vs XGBoost, each at its own out-of-fold threshold
uv run cs-tune-lr     # optional: LR grid, random and Optuna search, coefficients and odds ratios
uv run cs-final-compare  # optional: every model vs tuned XGBoost, curves, importance
uv run cs-regress     # optional: linear, Ridge and Lasso regression of the loan annuity
uv run cs-cv-compare  # optional: KFold vs StratifiedKFold on the production LR
uv run cs-classical   # optional: kNN and tree searches, tree vs bagging vs forest, validation curves
uv run cs-export      # registry @production -> models/pipeline.joblib
uv run cs-serve       # http://localhost:8080
```

No dataset? `uv run cs-synthetic-artifact --output models/pipeline.joblib`
fits the real pipeline on random rows, which is enough to start the service.
It is not a real model.

**docker-compose:** two of its three profiles share a model volume (the
`nn` profile is under [Neural networks](#neural-networks)). The `api` service
needs a model in that volume and exits at startup without one.

```bash
# With the dataset (after cs-download): train into the volume, then serve
docker compose --profile train --profile serve up --build   # MLflow, Prefect server, trainer, api + Redis on :8080

# Later runs reuse the filled volume
docker compose --profile serve up --build

# Without the dataset: a synthetic model on a bind mount (what CI runs)
uv run cs-synthetic-artifact --output /tmp/cs-model/pipeline.joblib
docker build --target serve -t credit-scoring/api:ci .
CS_MODEL_DIR=/tmp/cs-model docker compose -f docker-compose.yml \
  -f docker-compose.ci.yml --profile serve up --no-build
```

Behind a TLS-intercepting proxy, pass its CA bundle to the build:
`CS_CA_BUNDLE=$HOME/.ssl/cacert.pem docker compose --profile serve build`
(or `--profile nn build` for the job image).

**Kubernetes on kind:** see [`deploy/k8s/`](deploy/k8s/) and
[`deploy/kind/`](deploy/kind/). Needs `kind` and `kubectl` installed, and a
model at `models/pipeline.joblib` (from `cs-export`, or
`cs-synthetic-artifact --output models/pipeline.joblib`).

```bash
deploy/kind/bootstrap.sh            # cluster, ingress-nginx, metrics-server
deploy/k8s/deploy.sh dev            # TLS certificate, build, side-load, sync the model, apply, roll out
SMOKE_CACERT=deploy/k8s/tls/ca.crt \
  deploy/k8s/smoke.sh https://credit-dev.localtest.me credit-dev.localtest.me
deploy/k8s/operations-demo.sh dev   # rolling update, rollback, scaling, slow start
```

The Ingress serves HTTPS in both overlays. `deploy/k8s/tls.sh` creates a
local CA, limited to names under `localtest.me`, and one certificate per
overlay; all of them are gitignored. Plain HTTP answers `308` to the same path
on HTTPS, and the smoke test checks that.

## Neural networks

Three networks built with PyTorch, each trained, regularised and evaluated on
its own data type, logged to MLflow and run as a Prefect flow.

- **Document CNN.** A ResNet18 pretrained on ImageNet, given a new 16-class
  head and fine-tuned on scanned pages from RVL-CDIP (letter, form, invoice,
  budget, handwritten and 11 more). Training freezes the backbone for 3
  epochs, then unfreezes it at a lower learning rate. Pages are augmented with
  small rotations, crops and brightness/contrast jitter, never flipped.
- **Description LSTM.** A bidirectional LSTM over word embeddings predicts
  the loan purpose (12 classes) from the free text borrowers wrote on Lending
  Club applications. A TF-IDF + logistic regression baseline is trained on the
  same split with the same tokenizer and class weights.
- **Tabular MLP.** One multilayer perceptron over the Home Credit application
  columns: numbers are Box-Cox transformed, imputed and scaled, and each
  categorical column gets its own embedding. The same network is trained three
  times with a different output layer and loss: default (one logit, weighted
  binary cross-entropy), income type (four classes, class-weighted
  cross-entropy) and the loan annuity (one output, squared error on the log
  amount). For income type, every input that marks pensioners almost
  perfectly is left out: the employment columns, organisation, occupation,
  the work-address and work-phone flags and document 6.

All three use Adam with weight decay, `ReduceLROnPlateau`, gradient clipping and
early stopping that restores the best validation epoch.

### Results

Held-out test splits: 1,600 pages (100 per class) and 17,146 descriptions.
Macro-F1 is the main metric because the purposes are imbalanced.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| **ResNet18, pretrained + augmentation (served)** | **0.7275** | **0.7273** |
| ResNet18, pretrained, no augmentation | 0.7025 | 0.7057 |
| ResNet18, from scratch + augmentation | 0.6663 | 0.6626 |
| **TF-IDF + logistic regression (baseline)** | **0.5873** | **0.5444** |
| BiLSTM, class-weighted (served) | 0.5601 | 0.5081 |

- **Transfer learning mattered most.** With the same data, seed and 15-epoch
  budget, ImageNet weights beat training from scratch by 6.5 points of
  macro-F1.
- **Augmentation delayed overfitting.** Without it the network memorised the
  6,160 training pages within a few epochs. With it, validation loss bottomed
  two epochs later and 10% lower.
- **The baseline beats the LSTM.** Borrowers usually name the purpose
  ("wedding", "car") and the texts are short, so a bag of words already holds
  the signal. A second LSTM layer and a hyperparameter search did not
  change that (below).
- The most frequent CNN confusions are between pages with similar layouts:
  budget and invoice, scientific report and presentation, form and invoice,
  letter and memo. At 224 x 224 pixels the text is not
  legible, so the network classifies layout.

Tabular MLP on the Home Credit test rows (seed 42, best validation epoch):

| Task | Result | Reference on the same rows |
|---|---|---|
| Default | ROC-AUC 0.755, PR-AUC 0.236 | logistic regression 0.751 / 0.236, XGBoost 0.768 / 0.263 |
| Income type (4 classes) | accuracy 0.538, macro-F1 0.507 | always "Working": 0.516 / 0.170 |
| Annuity | R2 0.778, RMSE 6,865, MAE 4,240 | least squares: 0.666 / 8,423 / 5,683 |

- **The network matches logistic regression on default, not XGBoost.**
  Validation loss bottoms at epoch 6 and then rises while training loss keeps
  falling: after a few epochs the network memorises the training rows.
- **The annuity gains most:** R2 0.778 against 0.666, MAE 25% lower.

Further experiments, recorded and not served (`cs-compare-mlp`, `cs-tune-text`,
`cs-nn-export`, `cs-nn-embed`, `cs-detect-layout`, `cs-train-bert`,
`cs-train-lm`, `cs-train-title`):

| Experiment | Result |
|---|---|
| MLP size, default task | hidden (64, 32): 12,961 parameters, PR-AUC 0.241; hidden (256, 128): 72,097 parameters, PR-AUC 0.236. The large network overfits three epochs sooner |
| MLP under the classical comparison protocol | out-of-fold PR-AUC 0.229 (small) and 0.228 (large), level with logistic regression (0.228) and below XGBoost (0.248) |
| LSTM depth | 2 layers: macro-F1 0.510 against 0.508 for 1 layer, accuracy 3.8 points lower, 68% more run time |
| LSTM search (Optuna, 12 trials on 30% of the training texts, best setting refit on the full training split) | hidden 64, dropout 0.48, learning rate 2.8e-3: macro-F1 0.503, level with the default settings (0.508) and below the TF-IDF baseline (0.544) |
| ONNX export, CPU, one thread | onnxruntime predicts the same class as PyTorch on 2,000 test descriptions and 64 test pages; logits differ by at most 5.2e-6 (LSTM) and 3.4e-5 (ResNet18). Median latency per item: LSTM 0.37 ms against 1.04 ms, ResNet18 33.3 ms against 50.2 ms. The files are no smaller: 9.18 MB against the 9.45 MB bundle, which also holds the vocabulary, and 44.8 MB for both ResNet18 files |
| ResNet18 embeddings (512 values before the classifier) | 64% of each test page's 5 nearest neighbours share its class; per class this ranges from 0.88 (file folder) to 0.34 (scientific report) and follows the per-class F1 (Spearman 0.97) |
| DistilBERT fine-tuned on the descriptions (same split, loss and early stopping as the LSTM) | accuracy 0.609, macro-F1 0.594, against 0.587 / 0.544 for TF-IDF and 0.560 / 0.508 for the LSTM; the gain is largest in the small classes (vacation, house, moving: about +10 points each over TF-IDF). 67 M parameters, 16 minutes on the GPU for 3 epochs, best at epoch 2 |
| DistilGPT-2 fine-tuned as a language model of the descriptions (80,006 training texts, next-token prediction) | test perplexity 14.4, against 66.1 for the same model before fine-tuning; samples read like real descriptions but stay on credit cards and repeat stock phrases under greedy decoding (within-text distinct-2 0.87 greedy, 0.98 top-p, 0.99 real texts). 82 M parameters, 58 minutes on the GPU for 3 epochs, still improving at the cap |
| T5-small fine-tuned to write the loan title from the description (80,006 training pairs, beam search) | ROUGE-1 36.2 and BLEU-2 26.6 on 17,145 test titles, against 33.8 / 22.4 for always writing "debt consolidation" and 48.2 / 33.4 for the loan purpose written as a title; 80% of generated titles are one of two stock titles. Zero-shot, T5 copies the opening words (ROUGE-1 12.9). BLEU over 1- and 2-grams, since titles have two or three words |
| Page-layout detection (pretrained RT-DETRv2 trained on DocLayNet, 12 test pages, threshold 0.5) | 23 boxes per page; confident on typeset pages (scientific publication 0.89 mean score, advertisement 0.88), least on invoices (0.67) and handwriting (0.65). Forms come out as label-value pairs; a ruled payment grid comes back as both `form` and `table`. No mAP: the pages have no reference boxes |

- **Neither extra capacity nor tuning moves the networks.** On the default
  task the MLP stays level with logistic regression; on the descriptions the
  bag-of-words baseline still beats the LSTM.
- **Pretraining does.** DistilBERT, pretrained on general English and then
  fine-tuned, is the only network that beats the baseline on the
  descriptions, most where a class has few training texts.
- **A 12-trial search is a small sample.** Ten of its trials were random,
  so it found a setting as good as the default, not a better one.
- **The exported LSTM scores one text at a time.** Neither ONNX exporter
  handles packed sequences, so the export skips packing, which is exact for a
  text without padding. The service scores one text per job, so nothing is
  lost there.

### Data and training

```bash
uv run cs-nn-download-text       # Lending Club descriptions -> data/raw/lending_club/
uv run cs-nn-download-documents  # RVL-CDIP subset -> data/processed/documents/ as PNG
uv run cs-train-text             # Prefect flow: TF-IDF baseline + LSTM -> models/nn/text_lstm.pt
uv run cs-train-documents        # Prefect flow: ResNet18 transfer learning -> models/nn/document_cnn.pt
                                 # (--no-augment / --no-pretrained train the comparison variants)
uv run cs-train-mlp --task all   # Prefect flow: tabular MLP for default, income type and annuity
uv run cs-compare-mlp             # optional: small vs large MLP; MLP rows next to cs-final-compare's table
uv run cs-tune-text               # optional: 1- vs 2-layer LSTM, Optuna search on 30% of the texts; no bundle written
uv run cs-nn-export               # optional: both networks to ONNX (models/nn/onnx/), CPU benchmark against PyTorch
uv run cs-nn-embed                # optional: ResNet18 embeddings of the test pages, nearest neighbours, t-SNE
uv run cs-detect-layout           # optional: pretrained layout detector on 12 test pages, boxes drawn and counted
uv run cs-train-bert              # optional: fine-tune DistilBERT on the description split; not served
uv run cs-train-lm                # optional: fine-tune DistilGPT-2 on the descriptions; perplexity and samples
uv run cs-train-title             # optional: fine-tune T5-small to write the loan title from the description
```

`uv sync` installs PyTorch from the CUDA 13.0 index on Windows and from the
CPU-only index on Linux, where Docker and CI run. The text download needs the
same Kaggle credentials as `cs-download`. Training writes per-epoch metrics,
learning curves and confusion matrices to MLflow (experiments `nn-text`,
`nn-documents` and `nn-tabular`) and to `models/nn/reports/`.

### Run the job service

Classifying a page takes longer than scoring a row, so the networks are served
through a queue. `POST /texts` (`{"text": ...}`, up to 5000 characters) and
`POST /documents` (multipart field `file`, PNG, JPEG or TIFF up to 5 MB)
answer `202` with a `Location: /jobs/{id}` header. A worker process takes the
job from Redis and classifies it; poll the job until it is `done` or `failed`.
The API never loads PyTorch. The worker loads both bundles from
`CS_NN_MODEL_DIR` (default `models/nn`) and refuses to start without them.

With docker-compose (profile `nn`: Redis, the API on port 8090, workers that
read `./models/nn` read-only):

```bash
docker compose --profile nn up -d --build --scale nn-worker=2
```

Without Docker for the API and worker:

```bash
docker run --rm -d -p 6379:6379 redis:7-alpine
export CS_REDIS_URL=redis://localhost:6379/0
uv run cs-nn-serve               # job API on http://localhost:8090 (keeps running)
```

In a second terminal, with the same `CS_REDIS_URL`:

```bash
export CS_REDIS_URL=redis://localhost:6379/0
uv run cs-nn-worker              # classifies queued jobs with models/nn/*.pt
```

A text job:

```bash
curl -i -X POST http://localhost:8090/texts \
  -H 'Content-Type: application/json' \
  -d '{"text": "I would like to consolidate my credit card debt into one loan with a lower interest rate."}'
# HTTP/1.1 202 Accepted
# location: /jobs/0c3feed642b249778935e4655c341d8a
# {"job_id":"0c3feed642b249778935e4655c341d8a","status":"queued"}

curl http://localhost:8090/jobs/0c3feed642b249778935e4655c341d8a
# {"job_id":"0c3feed6...","kind":"text","status":"done",
#  "result":{"label":"credit_card","confidence":0.5638,
#            "probabilities":{"credit_card":0.5638,"debt_consolidation":0.3951,...}},"error":null}
```

A page: `curl -i -X POST http://localhost:8090/documents -F "file=@page.png;type=image/png"`.
Wrong content types and unreadable images get `415`, empty files `422`,
oversized ones `413`; none of them reach the queue. `GET /health` reports
whether Redis answers.

On kind, `deploy/k8s/deploy.sh dev` also builds the job image, copies
`models/nn/*.pt` to the node and rolls out `nn-api` and `nn-worker`, reachable
at `https://nn-dev.localtest.me`. Without the bundles it scales the worker to 0
and still deploys `/score`.

## Tests

```bash
uv run pytest
```

- Unit tests, Kubernetes manifest tests rendered from the overlays, and
  workflow tests for CI and CD.
- Coverage, measured in CI (`--cov`, configured in `pyproject.toml`): 95% of
  `src/` lines (94% with branches) on 2026-12-16, measured locally with the
  datasets present; CI runs without them, so its figure is lower. The least
  covered modules are `lr_search.py` (70% of lines), `train.py` (71%),
  `nn/tabular_comparison.py` (79%), `tune.py` (79%) and `flows.py` (81%).
  The gaps are mostly the command-line entry points and the paths that need
  Kaggle or a long MLflow run; the work they call is tested directly. Each CI
  run puts its line figure in the job summary.
- Tests marked `requires_data` skip when the dataset they need is not
  downloaded. `integration` tests skip when no stack is running. So a fresh
  clone passes with no data and no model.
- Integration tests against a running stack:
  `CS_INTEGRATION_BASE_URL=http://localhost:8080 uv run pytest tests/integration`.
  The job service has its own variable:
  `CS_NN_INTEGRATION_BASE_URL=http://localhost:8090 uv run pytest tests/integration/test_nn_stack.py`.
- Neural-network tests run on the CPU with tiny generated images and texts and
  random weights. None of them downloads data or pretrained weights.
- Load test:
  `REQUESTS_CA_BUNDLE=deploy/k8s/tls/ca.crt uv run --group load locust -f tests/load/locustfile.py --host https://credit-dev.localtest.me`.
  `CS_LOAD_REPEAT_RATE` sets the share of repeated payloads, which is the
  cache hit rate.

## Evidence by credential

Where each of the four micro-credentials is shown in this repository.

### Budowanie modeli uczenia maszynowego

| Outcome | Where |
|---|---|
| EDA: distributions, missing data and causes, outliers | [`notebooks/01-eda.ipynb`](notebooks/01-eda.ipynb), [`src/eda.py`](src/eda.py) |
| Engineered features, incl. debt-to-income and inquiries over time | [`src/features/ratios.py`](src/features/ratios.py), [`tests/test_features_ratios.py`](tests/test_features_ratios.py) |
| Several algorithms, imbalance handling, threshold | [`src/strategies.py`](src/strategies.py), [`src/trainer.py`](src/trainer.py), [`src/evaluation.py`](src/evaluation.py) |
| Fair LR vs XGBoost comparison, Box-Cox, selection | [`src/comparison.py`](src/comparison.py), [`src/transforms.py`](src/transforms.py), [`src/selection.py`](src/selection.py), [`src/final_comparison.py`](src/final_comparison.py) |
| Hyperparameter tuning | [`src/tune.py`](src/tune.py) (Optuna), [`src/lr_search.py`](src/lr_search.py), [`src/classical_models.py`](src/classical_models.py) (grid search) |
| Regression and cross-validation strategies | [`src/regression.py`](src/regression.py), [`src/cv_strategies.py`](src/cv_strategies.py) |
| Tracking, registry, quality gate | [`src/registry.py`](src/registry.py), [`src/quality_gate.py`](src/quality_gate.py), [`tests/test_training_golden.py`](tests/test_training_golden.py) |

### Budowanie modeli z wykorzystaniem sieci neuronowych

| Outcome | Where |
|---|---|
| CNN with transfer learning and augmentation (document images) | [`src/nn/image_model.py`](src/nn/image_model.py), [`src/nn/document_training.py`](src/nn/document_training.py) |
| RNN (LSTM) on text against a TF-IDF baseline | [`src/nn/text_model.py`](src/nn/text_model.py), [`src/nn/baseline.py`](src/nn/baseline.py), [`src/nn/text_search.py`](src/nn/text_search.py) |
| Tabular MLP: binary, multiclass, regression; size comparison | [`src/nn/tabular_model.py`](src/nn/tabular_model.py), [`src/nn/tabular_comparison.py`](src/nn/tabular_comparison.py) |
| Regularisation, early stopping, LR schedule | [`src/nn/training.py`](src/nn/training.py) |
| ONNX export and inference benchmark; CNN embeddings | [`src/nn/export.py`](src/nn/export.py), [`src/nn/embeddings.py`](src/nn/embeddings.py) |
| Object detection with a pretrained model (page layout) | [`src/nn/layout_detection.py`](src/nn/layout_detection.py) |
| Fine-tuning a pretrained BERT model on text | [`src/nn/bert_text.py`](src/nn/bert_text.py) |
| Decoder-only language model (DistilGPT-2), perplexity and samples | [`src/nn/language_model.py`](src/nn/language_model.py), [`src/nn/generation.py`](src/nn/generation.py) |
| Encoder-decoder (T5) generating titles, scored with ROUGE and BLEU | [`src/nn/title_generation.py`](src/nn/title_generation.py), [`src/nn/generation.py`](src/nn/generation.py) |
| Serving the networks | [`src/nn_service/`](src/nn_service/), the [Neural networks](#neural-networks) section |

### Implementacja systemow AI

| Outcome | Where |
|---|---|
| OOP: `DataLoader`, `Preprocessor`, `ModelTrainer`, `Predictor` | [`src/data_loader.py`](src/data_loader.py), [`src/preprocessor.py`](src/preprocessor.py), [`src/trainer.py`](src/trainer.py), [`src/predictor.py`](src/predictor.py) |
| Strategy pattern, SOLID | [`src/strategies.py`](src/strategies.py), [`tests/test_strategies.py`](tests/test_strategies.py) |
| One sklearn pipeline, no train/serve skew | [`src/preprocessing.py`](src/preprocessing.py), [`src/features/__init__.py`](src/features/__init__.py) |
| Orchestration with Prefect | [`src/flows.py`](src/flows.py), [`src/nn/flows.py`](src/nn/flows.py) |
| Unit and integration tests | [`tests/`](tests/), [`tests/integration/`](tests/integration/) |

### Wdrazanie modeli AI

| Outcome | Where |
|---|---|
| Async API, middleware, event logging, Redis cache | [`src/api/`](src/api/) |
| Multi-stage image, layer order, measured size and build time | [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), [`deploy/RUNBOOK.md`](deploy/RUNBOOK.md) |
| Multi-container stack, network, env file | [`docker-compose.yml`](docker-compose.yml), [`deploy/compose/api.env`](deploy/compose/api.env) |
| Container and cluster operations | [`deploy/RUNBOOK.md`](deploy/RUNBOOK.md), [`deploy/k8s/operations-demo.sh`](deploy/k8s/operations-demo.sh) |
| Kubernetes: namespaces, limits, probes, HPA, Service, Ingress | [`deploy/k8s/`](deploy/k8s/), [`deploy/kind/`](deploy/kind/) |
| Load tests | [`tests/load/`](tests/load/) |
| CI and a separate CD to Cloud Run | [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/cd.yml`](.github/workflows/cd.yml), [`deploy/cloudrun/deploy.sh`](deploy/cloudrun/deploy.sh) |
| Dependency audit, coverage, a summary from every CI and CD job | [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`scripts/ci_summary.py`](scripts/ci_summary.py) |
| Environments, promotion rules, rollback after a failed smoke test | the [Environments and promotion](#environments-and-promotion) section, [`deploy/cloudrun/traffic.sh`](deploy/cloudrun/traffic.sh) |
| Live service | the [Try it live](#try-it-live) section |

## Where things are

| Path | What |
|---|---|
| [`notebooks/01-eda.ipynb`](notebooks/01-eda.ipynb) | EDA: distributions, missing data by cause, outliers, feature decisions |
| [`src/`](src/) | Data loading, features, strategies, trainer, Prefect flow, gate, registry |
| [`src/api/`](src/api/) | FastAPI app, schemas, middleware, events, cache |
| [`src/nn/`](src/nn/) | Neural networks: datasets, tokenizer, CNN, LSTM and tabular MLP, shared training loop, inference |
| [`src/nn_service/`](src/nn_service/) | Job service: Redis queue, worker, job API |
| [`tests/`](tests/) | pytest suite, [`tests/integration/`](tests/integration/), [`tests/load/`](tests/load/) |
| [`Dockerfile`](Dockerfile) | Multi-stage build: `serve`, `trainer` and `nn-serve` targets |
| [`docker-compose.yml`](docker-compose.yml) | `serve`, `train` and `nn` profiles on one network; api settings in [`deploy/compose/api.env`](deploy/compose/api.env) |
| [`deploy/RUNBOOK.md`](deploy/RUNBOOK.md) | Docker and kubectl operations with measured output: build time, image size, stop vs kill, exec, cp, port-forward, teardown; Cloud Run manual rollback |
| [`deploy/k8s/`](deploy/k8s/) | Kustomize base plus `dev` / `prod` overlays, operations scripts |
| [`deploy/k8s/tls.sh`](deploy/k8s/tls.sh) | Local CA and per-overlay certificates for the Ingress |
| [`deploy/cloudrun/deploy.sh`](deploy/cloudrun/deploy.sh) | Cloud Run deploy: tagged revision with no traffic |
| [`deploy/cloudrun/traffic.sh`](deploy/cloudrun/traffic.sh) | Records the serving split CD rolls back to; manual rollback in the runbook |
| [`deploy/model-version`](deploy/model-version) | Registry version that serves in production |
| [`src/publish.py`](src/publish.py) | `cs-publish-model`: uploads the `@production` bundle and sets `deploy/model-version` |
| [`scripts/ci_summary.py`](scripts/ci_summary.py) | Step summaries: test counts, coverage, Locust, dependency audit |
| [`scripts/measure_pools.py`](scripts/measure_pools.py) | Sequential vs thread pool vs process pool timings |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | CI: lint and tests, image build, compose integration, kind + Locust gate |
| [`.github/workflows/cd.yml`](.github/workflows/cd.yml) | CD: Workload Identity Federation, smoke-gated traffic move |

## Known limitations

- **Publishing a model needs the laptop.** The MLflow registry is local, so
  `cs-publish-model` runs there, not in CD; committing
  `deploy/model-version` is still a person's step.
- **No Redis on Cloud Run** (cost and networking). The cache is shown in
  compose and on kind.
- **The scoring image is 857 MB** (219 MB compressed). Every cold start pays for it. It was
  measured, not slimmed.
- The Kubernetes `prod` overlay is declared and smoke-tested, not load-tested.
  Load numbers come from a single laptop.
- Running CD by hand (`workflow_dispatch`) skips the green-CI check. The
  tip-of-`main` guard, the `production` environment's branch rule and the
  smoke gates still apply.
- **Both neural-network tasks are learning exercises.** A real application
  form already records the loan purpose and the document type, so a bank
  would not predict them.
- The CNN trains on 6,160 pages out of RVL-CDIP's 400,000, with a 15-epoch
  budget and no hyperparameter search. The from-scratch comparison had not
  converged when its budget ran out.
- The job image is 2.07 GB, most of it CPU-only PyTorch. It also carries the
  scoring libraries (about 350 MB), which it never imports.
- CI builds the job image but does not run it: the trained bundles are not in
  git. The end-to-end runs through compose and kind are local.
- A job whose worker is killed mid-inference stays `running` until it expires
  (one hour), and the queue has no length cap.
