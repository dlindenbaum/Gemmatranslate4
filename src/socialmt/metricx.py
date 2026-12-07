"""MetricX-24 scorer (reference-based and QE), usable without the metricx repo.

TranslateGemma used MetricX-24 three ways: QE filtering of best-of-N synthetic data
(Sec. 2.1), as an RL reward with an empty reference (Sec. 4), and for evaluation
(Sec. 5.1). Scores are 0 (best) to 25 (worst), MQM-like.

The HF checkpoints are mT5 encoder-decoders whose regression head reads the logit of
token 250089 (``<extra_id_10>``) at the first decoder step; inputs are
``"source: ... candidate: ..."`` (+ ``" reference: ..."``) with the trailing EOS removed,
mirroring google-research/metricx ``models.py`` / ``predict.py``.

Sizes: ``google/metricx-24-hybrid-large-v2p6-bfloat16`` (1.2B, fast, good for RL
rewards), ``...-xl-v2p6-bfloat16`` (3.7B, default for filtering/eval),
``...-xxl-v2p6-bfloat16`` (13B, best agreement with humans).
"""

from __future__ import annotations

from typing import Sequence

import os

import torch

DEFAULT_MODEL = "google/metricx-24-hybrid-xl-v2p6-bfloat16"
# All MetricX-24 sizes share the mT5 vocabulary. The hub repo only has spiece.model,
# whose conversion needs a recent protobuf; METRICX_TOKENIZER can point at a directory
# with a pre-converted tokenizer.json (see scripts/hfjobs/run.sh push-assets).
_TOKENIZER = os.environ.get("METRICX_TOKENIZER", "google/mt5-xl")
_SCORE_TOKEN = 250089
MAX_INPUT_TOKENS = 1536


class MetricX:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None,
                 dtype: torch.dtype = torch.bfloat16, batch_size: int = 8,
                 max_batch: int | None = None):
        from transformers import AutoTokenizer, MT5ForConditionalGeneration

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER)
        self.model = MT5ForConditionalGeneration.from_pretrained(model_name, dtype=dtype)
        self.model.to(self.device).eval()
        self.batch_size = batch_size
        # Cap for short inputs (dynamic batching); None keeps fixed-size batches.
        self.max_batch = max_batch or batch_size

    @staticmethod
    def _format(source: str, hypothesis: str, reference: str | None) -> str:
        text = f"source: {source} candidate: {hypothesis}"
        if reference:
            text += f" reference: {reference}"
        return text

    @torch.inference_mode()
    def score(self, sources: Sequence[str], hypotheses: Sequence[str],
              references: Sequence[str | None] | None = None) -> list[float]:
        """Lower is better. Pass ``references=None`` for QE (reference-free) scoring."""
        refs = list(references) if references is not None else [None] * len(sources)
        assert len(sources) == len(hypotheses) == len(refs)
        texts = [self._format(s, h, r) for s, h, r in zip(sources, hypotheses, refs)]
        if not texts:
            return []
        eos = self.tokenizer.eos_token_id
        enc = self.tokenizer(texts, truncation=True, max_length=MAX_INPUT_TOKENS + 1)["input_ids"]
        enc = [ids[:-1] if ids and ids[-1] == eos else ids for ids in enc]
        # Longest-first so batches pad less, then restore order. ``batch_size`` is the
        # batch for the longest inputs; shorter inputs go in larger batches, bounded by
        # the same attention (batch x width^2) and activation (batch x width) budget.
        order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
        ref = max(len(enc[order[0]]), 1)
        attn_budget, tok_budget = self.batch_size * ref * ref, self.batch_size * ref
        scores: list[float] = [0.0] * len(texts)
        pad = self.tokenizer.pad_token_id
        start = 0
        while start < len(order):
            width = max(len(enc[order[start]]), 1)
            b = max(1, min(self.max_batch, attn_budget // (width * width), tok_budget * 2 // width))
            idx = order[start:start + b]
            start += len(idx)
            rows = [enc[i] for i in idx]
            input_ids = torch.tensor([e + [pad] * (width - len(e)) for e in rows], device=self.device)
            attn = (input_ids != pad).long()
            dec = torch.zeros((len(idx), 1), dtype=torch.long, device=self.device)
            logits = self.model(input_ids=input_ids, attention_mask=attn, decoder_input_ids=dec).logits
            preds = logits[:, 0, _SCORE_TOKEN].float().clamp(0, 25).tolist()
            for i, p in zip(idx, preds):
                scores[i] = p
        return scores

    def score_qe(self, sources: Sequence[str], hypotheses: Sequence[str]) -> list[float]:
        return self.score(sources, hypotheses, None)
