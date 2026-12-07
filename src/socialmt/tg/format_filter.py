"""Replication stage 2b: LLM formatting filter on the best-of-N selections.

TranslateGemma (Sec. 2.1) ran a Gemini-based filter after QE selection to drop
examples with formatting problems. Gemini's terms bar training competing models on its
output, so the teacher itself (Gemma 4 31B, served locally) does the check here. It
answers one yes/no question per example; only "no problem" examples are kept.

Reads ``<work_dir>/<synth.output>`` (best-of-N selections), writes
``synthetic.jsonl`` (kept) and ``format_rejected.jsonl``. Resumable.

Example:
  python -m socialmt.tg.format_filter --config configs/tg/data.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import yaml

from ..languages import language_name
from ..teacher import EndpointConfig, _Endpoint, run_closing, strip_wrapping

FORMAT_PROMPT = """You check machine translations for formatting problems before they are used as training data.

Source ({lang}):
<source>
{source}
</source>

English translation:
<translation>
{translation}
</translation>

Does the translation have any of these problems?
- It contains anything besides the translation: notes, explanations, alternatives, a title or label, quotes wrapped around it, or a reply to the text.
- Part of the source is left untranslated or left out.
- It is cut off, or repeats itself.
- Its line breaks, paragraphs, list structure or markup differ from the source.
- It is not in English.

Reply with only "yes" (it has a problem) or "no" (it is clean)."""


class FormatChecker(_Endpoint):
    async def check(self, source: str, lang: str, translation: str) -> bool | None:
        self._bind()
        prompt = FORMAT_PROMPT.format(lang=language_name(lang) or "unknown", source=source,
                                      translation=translation)
        async with self.sem:
            try:
                r = await self.client.chat.completions.create(
                    model=self.cfg.model, temperature=0.0, max_tokens=8,
                    messages=[{"role": "user", "content": prompt}])
            except Exception as e:
                print(f"[format] request failed: {type(e).__name__}: {e}")
                return None
        ans = strip_wrapping(r.choices[0].message.content or "").strip().lower()
        if ans.startswith("no"):
            return True
        if ans.startswith("yes"):
            return False
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/tg/data.yaml")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    s = cfg["synth"]
    work = Path(cfg["work_dir"])
    src_path = work / s.get("output", "synthetic_bon.jsonl")
    out_path, rej_path = work / "synthetic.jsonl", work / "format_rejected.jsonl"
    done = set()
    for p in (out_path, rej_path):
        if p.exists():
            done |= {json.loads(l)["id"] for l in open(p, encoding="utf-8") if l.strip()}
    rows = [json.loads(l) for l in open(src_path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r["id"] not in done]
    print(f"[format] {len(rows)} examples to check ({len(done)} done)")
    fcfg = {**s["teacher"], **s.get("format_filter", {})}
    fcfg.pop("enabled", None)
    checker = FormatChecker(EndpointConfig(**{k: v for k, v in fcfg.items()
                                               if k in EndpointConfig.__dataclass_fields__}))
    chunk = 2048
    n_keep = n_rej = 0
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]

        async def run():
            return await asyncio.gather(*(checker.check(r["source"], r["source_lang"], r["target"]) for r in part))
        oks = run_closing(run(), checker)
        with open(out_path, "a", encoding="utf-8") as fo, open(rej_path, "a", encoding="utf-8") as fr:
            for r, ok in zip(part, oks):
                if ok:
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n_keep += 1
                else:
                    r = {**r, "reason": "format" if ok is False else "format_check_failed"}
                    fr.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n_rej += 1
        print(f"[format] {min(i + chunk, len(rows))}/{len(rows)} kept={n_keep} rejected={n_rej}")


if __name__ == "__main__":
    main()
