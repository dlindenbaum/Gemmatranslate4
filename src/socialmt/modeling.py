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
               attn_implementation: str | None = None):
    from transformers import AutoModelForMultimodalLM

    kwargs: dict[str, Any] = dict(dtype=torch.bfloat16, device_map=device_map)
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if quantize_4bit:
        kwargs["quantization_config"] = bnb_config()
    return AutoModelForMultimodalLM.from_pretrained(model_id, **kwargs)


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
    ids = set(existing or []) | {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<turn|>")}
    return sorted(i for i in ids if i is not None and i >= 0)
