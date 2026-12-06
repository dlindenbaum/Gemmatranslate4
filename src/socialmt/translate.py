"""Translate social-media text into English with the fine-tuned model.

  python -m socialmt.translate --adapter outputs/sft-e4b "jajaja no puedo más 😂 @ana"
  python -m socialmt.translate --adapter outputs/sft-e4b --lang ja < posts.txt   # one post per line
  python -m socialmt.translate --adapter outputs/sft-e4b --jsonl in.jsonl --out out.jsonl
      (JSONL lines: {"text": ..., "lang": optional})

Leave --lang unset (``auto``) when the language is unknown or mixed.
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*")
    ap.add_argument("--model-id", default="google/gemma-4-E4B-it")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for a merged model)")
    ap.add_argument("--lang", default="auto")
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)

    from .inference import HFTranslator

    if args.jsonl:
        rows = [json.loads(l) for l in open(args.jsonl, encoding="utf-8") if l.strip()]
        texts = [r["text"] for r in rows]
        langs = [r.get("lang", args.lang) for r in rows]
    else:
        texts = [" ".join(args.text)] if args.text else [l.rstrip("\n") for l in sys.stdin if l.strip()]
        langs = [args.lang] * len(texts)
        rows = [{"text": t} for t in texts]

    tr = HFTranslator(args.model_id, adapter=args.adapter, quantize_4bit=args.four_bit,
                      batch_size=args.batch_size)
    outs = tr.translate(texts, langs)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r, o in zip(rows, outs):
                f.write(json.dumps({**r, "translation": o}, ensure_ascii=False) + "\n")
    else:
        for o in outs:
            print(o)


if __name__ == "__main__":
    main()
