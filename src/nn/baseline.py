"""TF-IDF + logistic regression: the cheap baseline the LSTM must be judged by."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import RANDOM_STATE
from nn.tokenizer import tokenize

# Word pairs such as "credit card" or "home improvement" carry the purpose
# more precisely than either word alone.
NGRAM_RANGE = (1, 2)
# Drops terms found in a single training text; they cannot generalise.
MIN_DF = 2
# Long texts repeat their topic words; log scaling stops length from dominating.
SUBLINEAR_TF = True
# The default 100 iterations stop before convergence on ~80k texts and 12 classes.
MAX_ITER = 2000


def build_tfidf_baseline() -> Pipeline:
    """Return an unfitted `Pipeline(TfidfVectorizer, LogisticRegression)`.

    The vectoriser splits words with the LSTM's `tokenize`, and the classifier
    uses balanced class weights, the same weighting as the LSTM's loss. Unlike
    the LSTM it reads the whole text, not the first `MAX_LEN` tokens.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=tokenize,
                    token_pattern=None,
                    lowercase=False,
                    ngram_range=NGRAM_RANGE,
                    min_df=MIN_DF,
                    sublinear_tf=SUBLINEAR_TF,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=MAX_ITER,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
