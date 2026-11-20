"""Fine-tune distilbert-base-uncased on train.csv (training only; needs `transformers`).

Inputs are produced exactly as at test time: link reduced by eval_project_b._hide_answers,
then preprocess.prepare_data. Best checkpoint (by val.csv accuracy) is saved to
distilbert/hf_ckpt/; run convert.py afterwards to build the torch-only model.pt.

Usage (repo root):  .venv/bin/python distilbert/train.py [--epochs 3] [--lr 3e-5]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from preprocess import prepare_data  # noqa: E402

LABELS = ["FoxNews", "NBC"]
BASE = "distilbert-base-uncased"
MAX_LEN = 48


def _load_eval():
    spec = importlib.util.spec_from_file_location("evalb", os.path.join(ROOT, "eval_project_b.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVAL = _load_eval()


def load_split(name):
    labels, hidden_csv = EVAL._hide_answers(os.path.join(ROOT, name))
    texts, _ = prepare_data(hidden_csv)
    os.unlink(hidden_csv)
    return texts, np.array([LABELS.index(l) for l in labels])


@torch.no_grad()
def evaluate(model, tok, texts, y, device, bs=256):
    model.eval()
    preds = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        preds.append(model(**enc).logits.argmax(-1).cpu().numpy())
    model.train()
    return float((np.concatenate(preds) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--evals-per-epoch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=HERE, help="where hf_ckpt/ and history.json go")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    Xtr, ytr = load_split("train.csv")
    Xva, yva = load_split("val.csv")
    Xvs, yvs = load_split("val_scraped.csv")
    tok = AutoTokenizer.from_pretrained(BASE)
    lens = [len(x) for x in tok(Xtr[:5000])["input_ids"]]
    print(f"device {device} | train {len(Xtr)} | token len p99 {np.percentile(lens, 99):.0f} max {max(lens)}")

    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(Xtr) / args.bs)
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    eval_every = steps_per_epoch // args.evals_per_epoch

    history, best, step, t0 = [], -1.0, 0, time.time()
    model.train()
    for ep in range(args.epochs):
        perm = np.random.permutation(len(Xtr))
        run_loss = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * args.bs:(b + 1) * args.bs]
            enc = tok([Xtr[i] for i in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            out = model(**enc, labels=torch.tensor(ytr[idx], device=device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            run_loss += out.loss.item(); step += 1
            if step % eval_every == 0 or step == total:
                va = evaluate(model, tok, Xva, yva, device)
                vs = evaluate(model, tok, Xvs, yvs, device)
                rec = {"step": step, "epoch": round(step / steps_per_epoch, 2), "train_loss": run_loss / eval_every,
                       "val_acc": va, "val_scraped_acc": vs, "elapsed_s": round(time.time() - t0)}
                history.append(rec); run_loss = 0.0
                flag = ""
                if va > best:
                    best = va; flag = "  *saved"
                    model.save_pretrained(os.path.join(args.out, "hf_ckpt")); tok.save_pretrained(os.path.join(args.out, "hf_ckpt"))
                print(json.dumps(rec) + flag, flush=True)
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump({"args": vars(args), "history": history, "best_val_acc": best}, f, indent=2)
    print(f"done. best val acc {best:.4f}")


if __name__ == "__main__":
    main()
