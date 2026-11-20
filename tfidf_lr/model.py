"""TF-IDF (word 1-2 grams + char 2-5 grams) + logistic regression, leaderboard-compatible.

Features come from stateless HashingVectorizers, so no vocabulary is stored. The only
learned state (IDF weights, LR coefficients, bias) lives in torch buffers, which
means it saves into / loads from a plain state_dict (model.pt) as the backend expects.
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

N_WORD = 2**20
N_CHAR = 2**20
LABELS = ["FoxNews", "NBC"]  # class 0, class 1


def make_vectorizers():
    word = HashingVectorizer(n_features=N_WORD, analyzer="word", ngram_range=(1, 2),
                             lowercase=True, alternate_sign=False, norm=None)
    char = HashingVectorizer(n_features=N_CHAR, analyzer="char_wb", ngram_range=(2, 5),
                             lowercase=True, alternate_sign=False, norm=None)
    return word, char


def tfidf_block(counts: sp.csr_matrix, idf: np.ndarray) -> sp.csr_matrix:
    """Sublinear tf (1 + log tf), times idf, then L2-normalise (matches sklearn TfidfTransformer)."""
    X = counts.astype(np.float64).tocsr(copy=True)
    X.data = 1.0 + np.log(X.data)
    X = X.multiply(idf.reshape(1, -1)).tocsr()
    return normalize(X, norm="l2")


def featurize(texts: List[str], idf_word: np.ndarray, idf_char: np.ndarray) -> sp.csr_matrix:
    word, char = make_vectorizers()
    return sp.hstack([tfidf_block(word.transform(texts), idf_word),
                      tfidf_block(char.transform(texts), idf_char)]).tocsr()


class Model(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.register_buffer("idf_word", torch.ones(N_WORD))
        self.register_buffer("idf_char", torch.ones(N_CHAR))
        self.register_buffer("coef", torch.zeros(N_WORD + N_CHAR))
        self.register_buffer("bias", torch.zeros(1))

    def decision_function(self, texts: Iterable[str]) -> np.ndarray:
        texts = [str(t) for t in texts]
        X = featurize(texts, self.idf_word.double().numpy(), self.idf_char.double().numpy())
        return X @ self.coef.double().numpy() + float(self.bias)

    @torch.no_grad()
    def predict(self, batch: Iterable[str]) -> List[str]:
        scores = self.decision_function(batch)
        return [LABELS[int(s > 0)] for s in scores]


def get_model() -> Model:
    return Model()
