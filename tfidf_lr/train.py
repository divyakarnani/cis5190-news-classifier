"""Train TF-IDF + LR on train.csv, tune C on val.csv, save model.pt.

Training links are reduced exactly the way the leaderboard reduces test links
(eval_project_b._hide_answers) and then passed through preprocess.prepare_data,
so training inputs match test-time inputs.

Usage (from repo root):  .venv/bin/python tfidf_lr/train.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from model import LABELS, Model, featurize, make_vectorizers  # noqa: E402
from preprocess import prepare_data  # noqa: E402


def _load_eval():
    spec = importlib.util.spec_from_file_location("evalb", os.path.join(ROOT, "eval_project_b.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_eval()


def load_split(name: str):
    """Returns (texts, y) with y in {0,1}, using the leaderboard's link reduction."""
    labels, hidden_csv = EVAL._hide_answers(os.path.join(ROOT, name))
    texts, _ = prepare_data(hidden_csv)
    os.unlink(hidden_csv)
    assert len(texts) == len(labels)
    return texts, np.array([LABELS.index(l) for l in labels])


def main():
    t0 = time.time()
    Xtr_txt, ytr = load_split("train.csv")
    Xva_txt, yva = load_split("val.csv")
    print(f"train {len(Xtr_txt)}  val {len(Xva_txt)}  ({time.time()-t0:.1f}s)")

    word, char = make_vectorizers()
    idf_w = TfidfTransformer(sublinear_tf=True).fit(word.transform(Xtr_txt)).idf_
    idf_c = TfidfTransformer(sublinear_tf=True).fit(char.transform(Xtr_txt)).idf_
    Xtr = featurize(Xtr_txt, idf_w, idf_c)
    Xva = featurize(Xva_txt, idf_w, idf_c)
    print(f"features {Xtr.shape}  ({time.time()-t0:.1f}s)")

    results, best = {}, None
    for C in [1, 3, 10, 30]:
        clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
        clf.fit(Xtr, ytr)
        acc = float((clf.predict(Xva) == yva).mean())
        results[C] = acc
        print(f"C={C:<4} val acc {acc:.4f}  ({time.time()-t0:.1f}s)")
        if best is None or acc > best[0]:
            best = (acc, C, clf)

    acc, C, clf = best
    print(f"best C={C}  val acc {acc:.4f}")
    m = Model()
    m.idf_word.copy_(torch.from_numpy(idf_w).float())
    m.idf_char.copy_(torch.from_numpy(idf_c).float())
    m.coef.copy_(torch.from_numpy(clf.coef_.ravel()).float())
    m.bias.fill_(float(clf.intercept_[0]))
    torch.save(m.state_dict(), os.path.join(HERE, "model.pt"))
    with open(os.path.join(HERE, "tuning.json"), "w") as f:
        json.dump({"val_acc_by_C": results, "best_C": C}, f, indent=2)
    print("saved tfidf_lr/model.pt")


if __name__ == "__main__":
    main()
