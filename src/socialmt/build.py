"""Stage 3: mix, split and pre-tokenize the SFT dataset.

Mixture (TranslateGemma Sec. 2-3, adapted to LoRA per gemma.ai/tuning):
* synthetic best-of-N translations (main body);
* human parallel data (code-mixed chat, your own data);
* English passthrough examples ("already English -> return unchanged");
* general chat replay. TranslateGemma mixed 30% generic instruction data into
  full-parameter SFT to stop the model overfitting to translation. LoRA forgets less,
  and gemma.ai/tuning recommends 5-15% replay, so the default here is 15%.

A share of translation examples (``auto_lang_fraction``) gets the "unknown source
language" prompt, because real posts often have no reliable language tag.

Outputs ``<work_dir>/sft/{train,validation}`` (HF datasets with ``input_ids`` and
``completion_mask``), ``test_native.jsonl`` (held-out native posts with teacher
references) and readable ``*.jsonl`` copies plus ``stats.json``.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from .checks import check_translation, match_line_breaks
from .languages import AUTO


def _read(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--model-id", default=None, help="tokenizer to use (defaults to build.tokenizer)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    from .prompt import set_prompt_style

    set_prompt_style(cfg.get("prompt_style"))
    b = cfg["build"]
    work = Path(cfg["work_dir"])
    rng = random.Random(b.get("seed", 42))

    synth = _read(work / "synthetic.jsonl")
    if b.get("normalize_line_breaks", False):
        synth = [{**r, "target": match_line_breaks(r["source"], r["target"])} for r in synth]
    # Re-apply the hard checks: rules added after synth ran (e.g. slash alternatives) still apply.
    n0 = len(synth)
    synth = [r for r in synth if check_translation(r["source"], r["target"], r["source_lang"]).hard_pass]
    print(f"[build] synthetic: {n0} -> {len(synth)} after re-checking hard rules")
    test_native = [r for r in synth if r.get("split") == "test"]
    synth = [r for r in synth if r.get("split") != "test"]
    parallel = _read(work / "parallel.jsonl")
    passthrough = _read(work / "passthrough.jsonl")
    replay = _read(work / "replay.jsonl")

    translate = []
    for r in synth + parallel:
        translate.append({"id": r["id"], "task": "translate", "source": r["source"],
                          "target": r["target"], "source_lang": r["source_lang"],
                          "origin": r["origin"], "kind": r.get("kind", "single")})
    n_pass = int(len(translate) * b["passthrough_fraction"])
    rng.shuffle(passthrough)
    for r in passthrough[:n_pass]:
        translate.append({**r, "task": "translate", "kind": "passthrough"})

    for r in translate:
        auto = r["source_lang"] == AUTO or rng.random() < b["auto_lang_fraction"]
        r["prompt_lang"] = AUTO if auto else r["source_lang"]

    # replay share of the *final* mix: n_replay / (n_translate + n_replay) = f
    f = b["replay_fraction"]
    n_replay = min(len(replay), int(len(translate) * f / (1 - f))) if f > 0 else 0
    rng.shuffle(replay)
    rows = translate + [{**r, "task": "chat"} for r in replay[:n_replay]]
    rng.shuffle(rows)

    # Validation split, stratified by task/language (gemma.ai/tuning: hold out 5-10%).
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(f"{r['task']}:{r.get('source_lang', '')}", []).append(r)
    train, val = [], []
    for g in groups.values():
        k = max(1, int(round(len(g) * b["val_fraction"]))) if len(g) >= 10 else 0
        val += g[:k]
        train += g[k:]

    from datasets import Dataset
    from transformers import AutoTokenizer

    from .tokenization import tokenize_record

    tok = AutoTokenizer.from_pretrained(args.model_id or b["tokenizer"])
    out_dir = work / "sft"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, split in (("train", train), ("validation", val)):
        toks, dropped = [], 0
        for r in split:
            t = tokenize_record(r, tok, b["max_length"])
            if t is None:
                dropped += 1
                continue
            toks.append({**t, "id": r["id"], "task": r["task"],
                         "source_lang": r.get("source_lang", ""), "kind": r.get("kind", "")})
        Dataset.from_list(toks).save_to_disk(str(out_dir / name))
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in split:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_prompt = sum(t["n_prompt_tokens"] for t in toks)
        n_comp = sum(t["n_completion_tokens"] for t in toks)
        stats[name] = {
            "examples": len(toks), "dropped_too_long": dropped,
            "prompt_tokens": n_prompt, "completion_tokens": n_comp,
            "by_task": Counter(t["task"] for t in toks),
            "by_kind": Counter(t["kind"] for t in toks),
            # Language mix measured in model tokens, as in TranslateGemma Fig. 1.
            "completion_tokens_by_lang": Counter(),
        }
        for t in toks:
            stats[name]["completion_tokens_by_lang"][t["source_lang"] or "chat"] += t["n_completion_tokens"]
        print(f"[build] {name}: {len(toks)} examples ({dropped} too long), "
              f"{n_comp} target tokens, {n_prompt} prompt tokens (masked)")

    with open(work / "test_native.jsonl", "w", encoding="utf-8") as fh:
        for r in test_native:
            fh.write(json.dumps({"id": r["id"], "source": r["source"], "reference": r["target"],
                                 "source_lang": r["source_lang"], "origin": r["origin"]},
                                ensure_ascii=False) + "\n")
    stats["test_native"] = len(test_native)
    json.dump(stats, open(out_dir / "stats.json", "w"), indent=2, default=dict)
    print(json.dumps(stats, indent=2, default=dict))


if __name__ == "__main__":
    main()
