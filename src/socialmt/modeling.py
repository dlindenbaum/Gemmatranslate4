"""Model / tokenizer / LoRA construction following gemma.ai/tuning (QLoRA page).

* ``AutoModelForMultimodalLM`` keeps the released Gemma 4 architecture (so the merged
  model serves in vLLM / converts to GGUF like the original). Vision/audio towers stay
  frozen; LoRA only touches the text decoder.
* NF4 + double quantization, bf16 compute *and* bf16 quant storage.
* Default attention (SDPA for the text decoder). Do NOT force
  ``attn_implementation="sdpa"``: the audio tower does not support it and loading fails;
  do not use FlashAttention-2 either (global layers use head_dim 512).
* LoRA on all seven projections of the text decoder ("Q and V only is insufficient").
  The regex anchors on ``language_model`` so the vision/audio towers (which also have
  ``q_proj``...) are never adapted. Embeddings, per-layer embeddings (E2B/E4B) and the
  MoE router (26B-A4B) stay frozen; TranslateGemma also froze embeddings, which helped
  languages and scripts missing from the SFT mix (Sec. 3).
"""

from __future__ import annotations

from typing import Any

import torch

TEXT_DECODER_TARGETS = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = "<pad>"
    return tok


def bnb_config():
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )


def load_model(model_id: str, quantize_4bit: bool = True, device_map: Any = "auto",
               attn_implementation: str | None = None, dtype: torch.dtype = torch.bfloat16):
    import transformers

    kwargs: dict[str, Any] = dict(dtype=dtype, device_map=device_map)
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if quantize_4bit:
        kwargs["quantization_config"] = bnb_config()
    # Gemma 4 loads as AutoModelForMultimodalLM; other checkpoints we compare against
    # (e.g. TranslateGemma, Gemma 3) may only register an image-text-to-text class.
    err = None
    for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(model_id, **kwargs)
        except ValueError as e:  # "Unrecognized configuration class ..."
            err = e
    raise err


# Parameters kept frozen in full fine-tuning. TranslateGemma froze the embeddings
# (Sec. 3: it helped languages/scripts missing from the SFT data). For Gemma 4 that
# means the token embeddings (tied with the output layer) and the per-layer embeddings
# of E2B/E4B; vision and audio towers are not trained either.
FULL_FT_FROZEN = (r"embed", r"lm_head", r"vision", r"audio")


def freeze_for_full_ft(model, cfg: dict | None = None) -> int:
    """Freeze embeddings and non-text towers; return the number of trainable parameters."""
    import re

    pats = [re.compile(p) for p in (cfg or {}).get("patterns", FULL_FT_FROZEN)]
    n = 0
    for name, p in model.named_parameters():
        p.requires_grad = not any(r.search(name) for r in pats)
        n += p.numel() if p.requires_grad else 0
    return n


def lora_config(r: int, alpha: int, dropout: float = 0.0, target_modules: str = TEXT_DECODER_TARGETS):
    from peft import LoraConfig

    return LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        target_modules=target_modules, task_type="CAUSAL_LM",
    )


def stop_token_ids(tokenizer, existing=None) -> list[int]:
    """Gemma 4 turns end with ``<turn|>`` (106); also stop on ``<eos>`` (1).

    ``existing`` (a model's ``generation_config.eos_token_id``) is kept, so the base's
    other stop ids (e.g. ``<|tool_response>`` = 50) survive.
    """
    if isinstance(existing, int):
        existing = [existing]
    ids = set(existing or []) | {tokenizer.eos_token_id}
    for t in ("<turn|>", "<end_of_turn>"):  # Gemma 4, Gemma 3 / TranslateGemma
        i = tokenizer.convert_tokens_to_ids(t)
        if i is not None and i != getattr(tokenizer, "unk_token_id", None):
            ids.add(i)
    return sorted(i for i in ids if i is not None and i >= 0)
