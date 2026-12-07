"""Add COMET-22 (TranslateGemma's second eval metric) to an evaluate.py output directory.

unbabel-comet pins transformers<5, which cannot load Gemma 4, so this runs in its own
environment and only touches JSON:

    python -m venv --system-site-packages /tmp/comet && /tmp/comet/bin/pip install unbabel-comet
    /tmp/comet/bin/python scripts/comet_score.py outputs/eval-xyz
    python -m socialmt.evaluate --render-only outputs/eval-xyz   # refresh report.md

Scores every segment that has a reference; writes ``comet22`` into segments.jsonl and
the per-system / per-group means into report.json.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    out = Path(sys.argv[1])
    model_name = sys.argv[2] if len(sys.argv) > 2 else "Unbabel/wmt22-comet-da"
    segs = [json.loads(l) for l in open(out / "segments.jsonl", encoding="utf-8")]
    todo = [s for s in segs if s.get("reference") and s.get("comet22") is None]
    if todo:
        from comet import download_model, load_from_checkpoint

        model = load_from_checkpoint(download_model(model_name))
        data = [{"src": s["source"], "mt": s["hyp"] or "", "ref": s["reference"]} for s in todo]
        scores = model.predict(data, batch_size=64, gpus=1, progress_bar=False).scores
        for s, c in zip(todo, scores):
            s["comet22"] = float(c)
    with open(out / "segments.jsonl", "w", encoding="utf-8") as f:
        for s in segs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    report = json.load(open(out / "report.json"))
    acc = defaultdict(list)
    for s in segs:
        if s.get("comet22") is not None:
            acc[(s["test_set"], s["system"], None)].append(s["comet22"])
            acc[(s["test_set"], s["system"], s.get("group") or s["lang"])].append(s["comet22"])
    for (ts, sysname, grp), v in acc.items():
        node = report.get(ts, {}).get(sysname)
        if node is None:
            continue
        tgt = node["overall"] if grp is None else node["by_lang"].get(grp)
        if tgt is not None:
            tgt["comet22"] = sum(v) / len(v)
    json.dump(report, open(out / "report.json", "w"), indent=2)
    print(f"[comet] scored {len(todo)} segments in {out}")


if __name__ == "__main__":
    main()
