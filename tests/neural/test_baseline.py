"""TF-IDF + logistic regression baseline for the text model."""

from __future__ import annotations

from sklearn.base import is_classifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from nn.baseline import build_tfidf_baseline
from nn.tokenizer import tokenize


def test_pipeline_is_tfidf_then_balanced_logistic_regression() -> None:
    pipeline = build_tfidf_baseline()
    assert isinstance(pipeline, Pipeline)
    assert [name for name, _ in pipeline.steps] == ["tfidf", "model"]
    assert isinstance(pipeline.named_steps["tfidf"], TfidfVectorizer)
    model = pipeline.named_steps["model"]
    assert isinstance(model, LogisticRegression)
    assert model.class_weight == "balanced"
    assert is_classifier(pipeline)


def test_pipeline_is_returned_unfitted() -> None:
    pipeline = build_tfidf_baseline()
    try:
        check_is_fitted(pipeline.named_steps["model"])
    except Exception:
        return
    raise AssertionError("baseline was returned fitted")


def test_vectoriser_splits_words_like_the_lstm_vocabulary() -> None:
    vectorizer = build_tfidf_baseline().named_steps["tfidf"]
    text = "I've paid $5,000 off my card!"
    assert vectorizer.build_tokenizer()(text) == tokenize(text)


def test_fits_and_predicts_a_small_corpus() -> None:
    texts = [
        "pay off my credit card",
        "credit card balance transfer",
        "high interest credit card",
        "buy a used car",
        "new car purchase",
        "car repairs and a new car",
    ] * 3
    labels = ["credit_card"] * 3 + ["car"] * 3
    pipeline = build_tfidf_baseline().fit(texts, labels * 3)
    assert list(pipeline.predict(["credit card payoff", "a car"])) == [
        "credit_card",
        "car",
    ]
