"""Fine-tuned DistilBERT (uncased) news-source classifier, implemented in plain torch.

The leaderboard backend has no `transformers`, so this file re-creates DistilBERT with
torch's built-in nn.TransformerEncoder (post-LayerNorm, exact GELU, eps=1e-12, which is
DistilBERT's layer) and a pure-Python WordPiece tokenizer. All weights, including the
tokenizer vocabulary (as a uint8 buffer), live in one state_dict -> model.pt.
Built by distilbert/convert.py from the checkpoint trained by distilbert/train.py.
"""
from __future__ import annotations

import unicodedata
from typing import Dict, Iterable, List

import torch
import torch.nn as nn

LABELS = ["FoxNews", "NBC"]  # class 0, class 1
VOCAB_SIZE = 30522
VOCAB_NBYTES = 231507  # len("\n".join(vocab).encode()) for distilbert-base-uncased
MAX_LEN = 48           # same truncation length used in training
D, HEADS, FFN, LAYERS = 768, 12, 3072, 6
CLS_ID, SEP_ID, PAD_ID, UNK_ID = 101, 102, 0, 100


# ---------------------------------------------------------------- tokenizer (BERT uncased)
def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF
            or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


def _basic_tokenize(text: str) -> List[str]:
    out = []
    for ch in text:  # clean text + pad CJK chars
        cp = ord(ch)
        if cp == 0 or cp == 0xFFFD or (unicodedata.category(ch).startswith("C") and ch not in "\t\n\r"):
            continue
        if ch in " \t\n\r" or unicodedata.category(ch) == "Zs":
            out.append(" ")
        elif _is_cjk(cp):
            out.append(f" {ch} ")
        else:
            out.append(ch)
    tokens = []
    for word in "".join(out).split():
        word = unicodedata.normalize("NFD", word.lower())
        word = "".join(c for c in word if unicodedata.category(c) != "Mn")
        cur = ""
        for c in word:
            if _is_punct(c):
                if cur:
                    tokens.append(cur)
                tokens.append(c); cur = ""
            else:
                cur += c
        if cur:
            tokens.append(cur)
    return tokens


def _wordpiece(word: str, vocab: Dict[str, int]) -> List[int]:
    if len(word) > 100:
        return [UNK_ID]
    ids, start = [], 0
    while start < len(word):
        end, found = len(word), None
        while start < end:
            piece = word[start:end] if start == 0 else "##" + word[start:end]
            if piece in vocab:
                found = vocab[piece]; break
            end -= 1
        if found is None:
            return [UNK_ID]
        ids.append(found); start = end
    return ids


# ---------------------------------------------------------------- model
class Model(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(VOCAB_SIZE, D)
        self.position_embeddings = nn.Embedding(MAX_LEN, D)
        self.emb_norm = nn.LayerNorm(D, eps=1e-12)
        layer = nn.TransformerEncoderLayer(D, HEADS, FFN, dropout=0.1, activation="gelu",
                                           layer_norm_eps=1e-12, batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.pre_classifier = nn.Linear(D, D)
        self.classifier = nn.Linear(D, 2)
        self.register_buffer("vocab_bytes", torch.zeros(VOCAB_NBYTES, dtype=torch.uint8))
        self._vocab: Dict[str, int] | None = None

    def _get_vocab(self) -> Dict[str, int]:
        if self._vocab is None:
            words = bytes(self.vocab_bytes.tolist()).decode("utf-8").split("\n")
            self._vocab = {w: i for i, w in enumerate(words)}
        return self._vocab

    def encode(self, texts: List[str]):
        vocab = self._get_vocab()
        seqs = []
        for t in texts:
            ids = [i for w in _basic_tokenize(str(t)) for i in _wordpiece(w, vocab)]
            seqs.append([CLS_ID] + ids[: MAX_LEN - 2] + [SEP_ID])
        L = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), L), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.bool)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = True
        return input_ids, mask

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.emb_norm(self.word_embeddings(input_ids) + self.position_embeddings(pos))
        x = self.encoder(x, src_key_padding_mask=~attention_mask)
        h = torch.relu(self.pre_classifier(x[:, 0]))
        return self.classifier(h)

    @torch.no_grad()
    def predict(self, batch: Iterable[str]) -> List[str]:
        self.eval()
        texts = list(batch)
        if not texts:
            return []
        ids, mask = self.encode(texts)
        return [LABELS[i] for i in self.forward(ids, mask).argmax(-1).tolist()]


def get_model() -> Model:
    return Model()
