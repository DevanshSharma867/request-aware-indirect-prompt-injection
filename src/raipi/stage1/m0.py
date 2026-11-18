"""
m0.py
=====
M0: TF-IDF (word 1-2-grams, min_df 2, sublinear tf; scikit-learn defaults otherwise) + logistic regression
(scikit-learn defaults, max_iter 1000), fit on v4 train. Deterministic (lbfgs); sees the whole text (no length limit).
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def fit(texts, labels):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    lr = LogisticRegression(max_iter=1000).fit(X, np.asarray(labels, dtype=int))
    return vec, lr


def score(model, texts) -> np.ndarray:
    vec, lr = model
    return lr.predict_proba(vec.transform(texts))[:, 1]


SETTINGS = {"tfidf": {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True},
            "logistic_regression": {"max_iter": 1000, "other": "scikit-learn defaults (C=1.0, lbfgs, l2)"}}
