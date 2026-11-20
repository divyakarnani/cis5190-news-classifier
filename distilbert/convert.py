"""Convert distilbert/hf_ckpt (transformers) -> distilbert/model.pt (torch-only Model), then
check that tokenization and predictions match the original on real headlines.

Usage (repo root):  .venv/bin/python distilbert/convert.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M  # noqa: E402
from train import load_split  # noqa: E402

CKPT = os.path.join(HERE, "hf_ckpt")


def convert(hf) -> dict:
    s = hf.state_dict()
    out = {
        "word_embeddings.weight": s["distilbert.embeddings.word_embeddings.weight"],
        "position_embeddings.weight": s["distilbert.embeddings.position_embeddings.weight"][: M.MAX_LEN],
        "emb_norm.weight": s["distilbert.embeddings.LayerNorm.weight"],
        "emb_norm.bias": s["distilbert.embeddings.LayerNorm.bias"],
        "pre_classifier.weight": s["pre_classifier.weight"], "pre_classifier.bias": s["pre_classifier.bias"],
        "classifier.weight": s["classifier.weight"], "classifier.bias": s["classifier.bias"],
    }
    for i in range(M.LAYERS):
        p, q = f"distilbert.transformer.layer.{i}.", f"encoder.layers.{i}."
        a = p + "attention."
        out[q + "self_attn.in_proj_weight"] = torch.cat([s[a + n + "_lin.weight"] for n in "qkv"])
        out[q + "self_attn.in_proj_bias"] = torch.cat([s[a + n + "_lin.bias"] for n in "qkv"])
        out[q + "self_attn.out_proj.weight"] = s[a + "out_lin.weight"]
        out[q + "self_attn.out_proj.bias"] = s[a + "out_lin.bias"]
        out[q + "linear1.weight"], out[q + "linear1.bias"] = s[p + "ffn.lin1.weight"], s[p + "ffn.lin1.bias"]
        out[q + "linear2.weight"], out[q + "linear2.bias"] = s[p + "ffn.lin2.weight"], s[p + "ffn.lin2.bias"]
        out[q + "norm1.weight"], out[q + "norm1.bias"] = s[p + "sa_layer_norm.weight"], s[p + "sa_layer_norm.bias"]
        out[q + "norm2.weight"], out[q + "norm2.bias"] = s[p + "output_layer_norm.weight"], s[p + "output_layer_norm.bias"]
    return out


def main():
    tok = AutoTokenizer.from_pretrained(CKPT)
    hf = AutoModelForSequenceClassification.from_pretrained(CKPT).eval()

    vocab = [w for w, _ in sorted(tok.vocab.items(), key=lambda kv: kv[1])]
    vb = "\n".join(vocab).encode("utf-8")
    assert len(vocab) == M.VOCAB_SIZE and len(vb) == M.VOCAB_NBYTES, (len(vocab), len(vb))

    sd = {k: v.detach().clone().half() for k, v in convert(hf).items()}  # fp16 halves the file size
    sd["vocab_bytes"] = torch.tensor(list(vb), dtype=torch.uint8)

    ours = M.Model()
    missing, unexpected = ours.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, strict=False)
    assert not unexpected and set(missing) == set(), (missing, unexpected)
    ours.eval()

    # parity on every val/test/val_scraped headline plus odd strings
    texts = []
    for name in ["val.csv", "test.csv", "val_scraped.csv"]:
        texts += load_split(name)[0]
    texts += ["", "café façade naïve", "U.S. says 'no'—again!", "x" * 150, "北京 news"]
    tok_mismatch = 0
    for t in texts:
        ref = tok(t, truncation=True, max_length=M.MAX_LEN)["input_ids"]
        ids, _ = ours.encode([t])
        tok_mismatch += ids[0].tolist() != ref
    print(f"tokenizer mismatches: {tok_mismatch}/{len(texts)}")

    pred_mismatch, max_diff = 0, 0.0
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = texts[i:i + 64]
            enc = tok(b, padding=True, truncation=True, max_length=M.MAX_LEN, return_tensors="pt")
            ref = hf(**enc).logits
            ids, mask = ours.encode(b)
            got = ours(ids, mask)
            max_diff = max(max_diff, (ref - got).abs().max().item())
            pred_mismatch += int((ref.argmax(-1) != got.argmax(-1)).sum())
    print(f"prediction mismatches: {pred_mismatch}/{len(texts)} | max logit diff {max_diff:.4f}")

    torch.save(sd, os.path.join(HERE, "model.pt"))
    print(f"saved distilbert/model.pt ({os.path.getsize(os.path.join(HERE, 'model.pt'))/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
