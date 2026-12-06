"""Turn prompt/target records into pre-tokenized SFT examples with a completion mask.

Why not let TRL tokenize conversational prompt/completion data?
TRL renders ``prompt`` with ``add_generation_prompt=True`` and ``prompt + completion``
without it, then masks the common prefix. For Gemma 4 12B / 26B-A4B / 31B these differ
(the generation prompt ends in an empty ``<|channel>thought\\n<channel|>`` block that the
full render omits), so TRL drops that block from the training sequence and the model
trains on a context it never sees at inference. We pre-tokenize instead:

    input_ids       = tok(generation_prompt) + tok(target + "<turn|>")
    completion_mask = 0 ... 0                  1 ... 1

Both parts are tokenized with ``add_special_tokens=False`` because the chat template
already emits ``<bos>`` (avoids a double BOS).
"""

from __future__ import annotations

from typing import Any

from .prompt import build_messages, render_completion, render_generation_prompt


def record_messages(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Prompt messages for a dataset record.

    Translation records carry ``source``/``source_lang``; replay (general chat) records
    carry ``messages`` whose last turn is the assistant target.
    """
    if rec.get("task", "translate") == "translate":
        return build_messages(rec["source"], rec.get("prompt_lang", rec.get("source_lang")))
    msgs = rec["messages"]
    assert msgs[-1]["role"] == "assistant", "replay record must end with an assistant turn"
    return [{"role": m["role"], "content": m["content"]} for m in msgs[:-1]]


def record_target(rec: dict[str, Any]) -> str:
    if rec.get("task", "translate") == "translate":
        return rec["target"]
    return rec["messages"][-1]["content"]


def tokenize_record(rec: dict[str, Any], tokenizer, max_length: int) -> dict[str, Any] | None:
    prompt_text = render_generation_prompt(tokenizer, record_messages(rec))
    completion_text = render_completion(record_target(rec))
    p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_length:
        return None  # never truncate a target: a cut-off translation teaches truncation
    return {
        "input_ids": p_ids + c_ids,
        "completion_mask": [0] * len(p_ids) + [1] * len(c_ids),
        "n_prompt_tokens": len(p_ids),
        "n_completion_tokens": len(c_ids),
    }
