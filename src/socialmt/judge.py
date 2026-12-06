"""Stage 2b: LLM-judge filter for QE-selected synthetic data (deferred mode).

Used when ``synth.judge.defer: true``: the GPU job writes ``synthetic_qe.jsonl``
(best-of-N, MetricX-QE <= ``max_qe_if_judge_perfect``); this stage rates each example with
the judge and applies the two-tier gate, appending to ``synthetic.jsonl`` /
``judge_rejected.jsonl``. Resumable.

  python -m socialmt.judge --config configs/data.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .synth import _done_ids, _read_jsonl, apply_judge
from .teacher import EndpointConfig, Judge


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--chunk-size", type=int, default=256)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    s = cfg["synth"]
    work = Path(cfg["work_dir"])
    # Own reject file: synthetic_rejected.jsonl belongs to the synth stage (and its job sync).
    out_path, rej_path = work / "synthetic.jsonl", work / "judge_rejected.jsonl"

    rows = _read_jsonl(work / "synthetic_qe.jsonl")
    done = _done_ids(out_path) | _done_ids(rej_path)
    rows = [r for r in rows if r["id"] not in done]
    print(f"[judge] {len(rows)} examples to rate ({len(done)} already done)")
    jcfg = {k: v for k, v in s["judge"].items() if k not in ("enabled", "defer")}
    judge = Judge(EndpointConfig(**jcfg))
    n_kept = n_rej = 0
    for i in range(0, len(rows), args.chunk_size):
        kept, rej = apply_judge(rows[i:i + args.chunk_size], judge, s)
        n_kept, n_rej = n_kept + len(kept), n_rej + len(rej)
        with open(out_path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in kept)
        with open(rej_path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rej)
        print(f"[judge] {min(i + args.chunk_size, len(rows))}/{len(rows)} kept={n_kept} rejected={n_rej}")


if __name__ == "__main__":
    main()
