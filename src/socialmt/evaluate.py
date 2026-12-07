"""Stage 5: compare systems (base vs fine-tuned vs teacher) on social-media test sets.

Evaluation mirrors TranslateGemma (Sec. 5): MetricX-24 (lower is better) and a second
metric not used for selection (chrF, and COMET-22 via scripts/comet_score.py, which
needs its own environment because unbabel-comet pins transformers<5) so gains are not
just metric overfitting. Every system gets the same prompt and greedy decoding.
Social-media checks (mentions/URLs/emojis kept, no commentary, not answering, actually
translated) are reported as pass rates. TranslateGemma's one human-eval regression
(ja->en) came from named-entity errors that metric averages hid, so per-language tables
and the check columns matter as much as the headline number.

Test sets:
* ``wmt24pp``: WMT24++ social domain (Mastodon), reversed to xx->en, human references.
* ``native``: held-out native posts (never trained on), teacher best-of-N references.
  Use MetricX-QE as the main number here, since the reference is synthetic.

Example:
  python -m socialmt.evaluate --config configs/eval.yaml
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from .checks import check_translation, summarize


def _read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def _subsample(rows, per_lang, seed=0):
    import random

    by = defaultdict(list)
    for r in rows:
        by[r.get("group") or r["source_lang"]].append(r)
    out = []
    for lang, rs in sorted(by.items()):
        random.Random(seed).shuffle(rs)
        out += rs[:per_lang] if per_lang else rs
    return out


def make_translator(spec: dict):
    from .inference import HFTranslator, OpenAITranslator

    kind = spec.get("backend", "hf")
    if kind == "hf":
        return HFTranslator(spec["model_id"], adapter=spec.get("adapter"),
                            quantize_4bit=spec.get("quantize_4bit", False),
                            batch_size=spec.get("batch_size", 8),
                            chat_format=spec.get("chat_format", "gemma4"))
    if kind == "openai":
        system = spec.get("system_prompt")
        if system == "teacher_style_guide":  # how the training targets were produced
            from .teacher import TEACHER_STYLE_GUIDE
            system = TEACHER_STYLE_GUIDE
        return OpenAITranslator(spec["base_url"], spec["model"], api_key_env=spec.get("api_key_env", "OPENAI_API_KEY"),
                                max_concurrency=spec.get("max_concurrency", 32), system_prompt=system)
    raise ValueError(kind)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--limit-per-lang", type=int, default=None)
    ap.add_argument("--render-only", metavar="DIR", help="re-render DIR/report.md from DIR/report.json")
    args = ap.parse_args(argv)
    if args.render_only:
        d = Path(args.render_only)
        md = render_markdown(json.load(open(d / "report.json")))
        (d / "report.md").write_text(md, encoding="utf-8")
        print(md)
        return
    cfg = yaml.safe_load(open(args.config))
    from .prompt import set_prompt_style

    set_prompt_style(cfg.get("prompt_style"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    per_lang = args.limit_per_lang or cfg.get("max_per_lang")

    test_sets = {name: _subsample(_read(path), per_lang) for name, path in cfg["test_sets"].items()
                 if Path(path).exists()}
    for name, rows in test_sets.items():
        print(f"[eval] {name}: {len(rows)} segments")

    # 1. Generate (one system in memory at a time). Cached per system/test set.
    hyps: dict[str, dict[str, list[str]]] = {}
    for sys in cfg["systems"]:
        hyps[sys["name"]] = {}
        todo = []
        for ts in test_sets:
            cache = out_dir / f"hyp.{sys['name']}.{ts}.jsonl"
            if cache.exists():
                hyps[sys["name"]][ts] = [json.loads(l)["hyp"] for l in open(cache, encoding="utf-8")]
            else:
                todo.append(ts)
        if not todo:
            continue
        try:  # one unavailable system (gated repo, OOM) must not sink the others
            tr = make_translator(sys)
            for ts in todo:
                rows = test_sets[ts]
                outs = tr.translate([r["source"] for r in rows], [r["source_lang"] for r in rows])
                hyps[sys["name"]][ts] = outs
                with open(out_dir / f"hyp.{sys['name']}.{ts}.jsonl", "w", encoding="utf-8") as f:
                    for r, h in zip(rows, outs):
                        f.write(json.dumps({"id": r["id"], "hyp": h}, ensure_ascii=False) + "\n")
                print(f"[eval] generated {sys['name']} / {ts}")
            tr.unload()
        except Exception as e:
            print(f"[eval] SKIPPING system {sys['name']}: {type(e).__name__}: {e}")
            if not hyps[sys["name"]] or len(hyps[sys["name"]]) < len(test_sets):
                del hyps[sys["name"]]

    # 2. Score.
    from sacrebleu.metrics import CHRF

    from .metricx import MetricX

    mx = MetricX(cfg.get("metricx_model", "google/metricx-24-hybrid-xl-v2p6-bfloat16"),
                 batch_size=cfg.get("metricx_batch_size", 8))
    chrf = CHRF()
    report: dict = {}
    segments = []
    for ts, rows in test_sets.items():
        srcs = [r["source"] for r in rows]
        refs = [r.get("reference") for r in rows]
        for sname, sh in hyps.items():
            h = sh[ts]
            qe = mx.score_qe(srcs, h)
            ref = mx.score(srcs, h, refs) if all(refs) else [None] * len(h)
            chk = [check_translation(s, x, r["source_lang"]) for s, x, r in zip(srcs, h, rows)]
            by_lang = defaultdict(list)
            for i, r in enumerate(rows):
                by_lang[r.get("group") or r["source_lang"]].append(i)
                segments.append({"test_set": ts, "system": sname, "id": r["id"], "lang": r["source_lang"],
                                 "group": r.get("group"), "domain": r.get("domain"),
                                 "source": r["source"], "reference": r.get("reference"), "hyp": h[i],
                                 "metricx_qe": qe[i], "metricx_ref": ref[i],
                                 "checks": chk[i].as_dict()})

            def agg(ix):
                d = {"n": len(ix), "metricx_qe": sum(qe[i] for i in ix) / len(ix)}
                if all(refs):
                    d["metricx_ref"] = sum(ref[i] for i in ix) / len(ix)
                    d["chrf"] = chrf.corpus_score([h[i] for i in ix], [[refs[i] for i in ix]]).score
                d.update({f"chk_{k}": v for k, v in summarize([chk[i] for i in ix]).items()})
                return d

            report.setdefault(ts, {})[sname] = {
                "overall": agg(list(range(len(rows)))),
                "by_lang": {l: agg(ix) for l, ix in sorted(by_lang.items())},
            }

    json.dump(report, open(out_dir / "report.json", "w"), indent=2)
    with open(out_dir / "segments.jsonl", "w", encoding="utf-8") as f:
        for s in segments:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    md = render_markdown(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)


def render_markdown(report: dict) -> str:
    cols = [("metricx_ref", "MetricX↓"), ("metricx_qe", "MetricX-QE↓"), ("comet22", "COMET-22↑"), ("chrf", "chrF↑"),
            ("chk_hard_pass", "hard checks↑"), ("chk_mentions_ok", "@ kept"),
            ("chk_emojis_ok", "emoji kept"), ("chk_no_commentary", "no commentary"),
            ("chk_not_answering", "not answering"), ("chk_translated", "translated")]
    lines = []
    for ts, systems in report.items():
        lines.append(f"\n## {ts}\n")
        present = [c for c in cols if any(c[0] in s["overall"] for s in systems.values())]
        lines.append("| system | n | " + " | ".join(h for _, h in present) + " |")
        lines.append("|---|---|" + "---|" * len(present))
        for sname, s in systems.items():
            o = s["overall"]
            lines.append(f"| {sname} | {o['n']} | " + " | ".join(_fmt(o.get(k)) for k, _ in present) + " |")
        langs = sorted({l for s in systems.values() for l in s["by_lang"]})
        key = "metricx_ref" if any("metricx_ref" in s["overall"] for s in systems.values()) else "metricx_qe"
        lines.append(f"\nPer-language {key} (lower is better):\n")
        lines.append("| lang | " + " | ".join(systems) + " |")
        lines.append("|---|" + "---|" * len(systems))
        for l in langs:
            lines.append(f"| {l} | " + " | ".join(_fmt(systems[s]["by_lang"].get(l, {}).get(key)) for s in systems) + " |")
    return "\n".join(lines) + "\n"


def _fmt(v):
    if v is None:
        return "–"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


if __name__ == "__main__":
    main()
