"""Stage 2b (alternative): Claude as the LLM judge, through the Anthropic Message Batches API.

Same job as ``socialmt.judge`` (rate each QE-selected synthetic example on accuracy,
register, naturalness and format, then apply the two-tier gate), but the ratings come
from Claude via the Batches API (50% of standard price, usually done within the hour).
Structured outputs guarantee a valid JSON rating. Claude only grades: its text never
enters the training data.

  export ANTHROPIC_API_KEY=...        # or `ant auth login`
  python -m socialmt.judge_claude --config configs/data.yaml --sample 40   # sync pilot, prints cost
  python -m socialmt.judge_claude --config configs/data.yaml               # full batch (resumable)

The batch id is stored in ``work/judge_claude_batch.json``; re-running while a batch is in
flight picks it up instead of submitting another. Results append to ``synthetic.jsonl`` /
``judge_rejected.jsonl`` like the default judge, so use one judge or the other per run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from .languages import language_name
from .synth import _done_ids, _read_jsonl, judge_gate

CRITERIA = ("accuracy", "register", "naturalness", "format")

SYSTEM = """You are an expert reviewer of translations of social media posts and informal messages into English.

Rate the translation from 1 (very poor) to 5 (excellent) on each criterion:
- accuracy: meaning is complete and correct; nothing added or left out; names and entities are right.
- register: tone, slang, humor, sarcasm, politeness and profanity level match the source.
- naturalness: reads like something a native English speaker would actually post (not translationese).
- format: @mentions, #hashtags, URLs, emojis and line breaks kept; no commentary, notes, quotes or alternatives added; the message is translated, not answered.

A 5 means you would not change anything. Put the main problem, if any, in "issues" (one short sentence; empty if none)."""

SCHEMA = {
    "type": "object",
    "properties": {**{k: {"type": "integer", "enum": [1, 2, 3, 4, 5]} for k in CRITERIA},
                   "issues": {"type": "string"}},
    "required": [*CRITERIA, "issues"],
    "additionalProperties": False,
}

# $ per million tokens (input, output), standard API; batches are half of this.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0),
          "claude-haiku-5-5": (0.10, 0.50)}


def _params(row: dict, jc: dict) -> dict:
    lang = language_name(row.get("source_lang")) or "unknown/mixed language"
    user = (f"Source ({lang}):\n<source>\n{row['source']}\n</source>\n\n"
            f"English translation:\n<translation>\n{row['target']}\n</translation>")
    return {
        "model": jc["model"],
        "max_tokens": jc.get("max_tokens", 4096),
        "system": SYSTEM,
        "messages": [{"role": "user", "content": user}],
        "output_config": {"effort": jc.get("effort", "medium"),
                          "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def _parse(message) -> dict | None:
    if message.stop_reason != "end_turn":  # refusal / max_tokens: no rating
        return None
    text = next((b.text for b in message.content if b.type == "text"), "")
    try:
        data = json.loads(text)
        return {**{k: float(data[k]) for k in CRITERIA}, "issues": data.get("issues", "")}
    except (ValueError, KeyError, TypeError):
        return None


def _cost(usage_in: int, usage_out: int, model: str, batch: bool) -> float:
    p_in, p_out = PRICES.get(model, (0.0, 0.0))
    return (usage_in * p_in + usage_out * p_out) / 1e6 * (0.5 if batch else 1.0)


def _write(kept, rej, out_path: Path, rej_path: Path):
    with open(out_path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in kept)
    with open(rej_path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rej)


def run_sample(rows: list[dict], jc: dict, s: dict, n: int, n_total: int):
    """Synchronous pilot on n rows: prints ratings and projects the batch cost. Writes nothing."""
    import anthropic

    client = anthropic.Anthropic()
    tin = tout = 0
    kept = 0
    for row in rows[:n]:
        msg = client.messages.create(**_params(row, jc))
        tin, tout = tin + msg.usage.input_tokens, tout + msg.usage.output_tokens
        rt = _parse(msg)
        ok, _ = judge_gate(row, rt, s)
        kept += ok
        scores = " ".join(f"{k[0]}{int(rt[k])}" for k in CRITERIA) if rt else msg.stop_reason
        print(f"{'KEEP' if ok else 'drop'} qe={row['qe']:.1f} {row.get('source_lang')} {scores} "
              f"| {row['source'][:60]!r} -> {row['target'][:60]!r}"
              + (f"\n      issues: {rt['issues']}" if rt and rt["issues"] else ""))
    n = min(n, len(rows))
    per = _cost(tin, tout, jc["model"], batch=True) / max(n, 1)
    print(f"\n[judge-claude] {n} rated, kept {kept}; avg {tin / n:.0f} in / {tout / n:.0f} out tokens")
    print(f"[judge-claude] projected batch cost for {n_total} examples: ${per * n_total:.0f} "
          f"(standard API: ${2 * per * n_total:.0f})")


def run_batch(rows: list[dict], jc: dict, s: dict, work: Path, out_path: Path, rej_path: Path,
              poll: int = 60):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    state_path = work / "judge_claude_batch.json"
    by_id = {r["id"]: r for r in rows}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        print(f"[judge-claude] resuming batch {state['batch_id']}")
    else:
        # custom_id must be short and [a-zA-Z0-9_-]; map back through an index.
        index = {f"r{i}": r["id"] for i, r in enumerate(rows)}
        batch = client.messages.batches.create(requests=[
            Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**_params(by_id[rid], jc)))
            for cid, rid in index.items()])
        state = {"batch_id": batch.id, "index": index}
        state_path.write_text(json.dumps(state))
        print(f"[judge-claude] submitted batch {batch.id} with {len(index)} requests")

    while True:
        b = client.messages.batches.retrieve(state["batch_id"])
        c = b.request_counts
        print(f"[judge-claude] {b.processing_status}: processing={c.processing} succeeded={c.succeeded} "
              f"errored={c.errored} expired={c.expired}", flush=True)
        if b.processing_status == "ended":
            break
        time.sleep(poll)

    kept, rej, tin, tout = [], [], 0, 0
    for res in client.messages.batches.results(state["batch_id"]):
        rid = state["index"].get(res.custom_id)
        row = by_id.get(rid)
        if row is None:  # already written by an earlier run
            continue
        rt = None
        if res.result.type == "succeeded":
            msg = res.result.message
            tin, tout = tin + msg.usage.input_tokens, tout + msg.usage.output_tokens
            rt = _parse(msg)
        elif res.result.type in ("errored", "expired", "canceled"):
            continue  # left for the next run
        ok, x = judge_gate(row, rt, s)
        (kept if ok else rej).append(x)
    _write(kept, rej, out_path, rej_path)
    state_path.unlink()
    print(f"[judge-claude] kept={len(kept)} rejected={len(rej)}; "
          f"tokens in={tin} out={tout}; cost ${_cost(tin, tout, jc['model'], True):.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--sample", type=int, default=0, help="synchronous pilot on N examples; writes nothing")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    s = cfg["synth"]
    jc = s["judge_claude"]
    work = Path(cfg["work_dir"])
    out_path, rej_path = work / "synthetic.jsonl", work / "judge_rejected.jsonl"

    rows = _read_jsonl(work / "synthetic_qe.jsonl")
    done = _done_ids(out_path) | _done_ids(rej_path)
    todo = [r for r in rows if r["id"] not in done]
    print(f"[judge-claude] {jc['model']} effort={jc.get('effort', 'medium')}: "
          f"{len(todo)} examples to rate ({len(done)} already done)")
    if args.sample:
        run_sample(todo, jc, s, args.sample, len(todo))
    elif todo or (work / "judge_claude_batch.json").exists():
        run_batch(todo, jc, s, work, out_path, rej_path)


if __name__ == "__main__":
    main()
