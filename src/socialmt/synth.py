"""Stage 2: synthetic translations via best-of-N teacher sampling + QE selection.

TranslateGemma recipe (arXiv:2601.09012, Sec. 2.1), scaled down:

1. *Source pre-selection* (optional, ``preselect.enabled``): for each source take one
   greedy and one T=1.0 sample, score both with MetricX-24-QE, and keep the sources
   where sampling improves most over greedy. Those benefit most from best-of-N decoding.
   TranslateGemma used 2 samples as a cheap stand-in for 128.
2. *Best-of-N*: draw N samples (TranslateGemma: 128 from Gemini 2.5 Flash; default
   here: 8) plus the greedy output, drop candidates that fail the hard social-media
   checks, and keep the one with the best (lowest) MetricX-24-QE score.
3. *Formatting / quality filter*: TranslateGemma ran an extra Gemini-based formatting
   filter. Here an LLM judge from a different model family rates accuracy, register,
   naturalness and format (1-5). Two-tier gate: QE <= ``max_qe`` needs judge >=
   ``judge_min``; ``max_qe`` < QE <= ``max_qe_if_judge_perfect`` needs a perfect judge score
   (MetricX-QE alone over-penalises good translations of slangy text).

Resumable: records already in the output file are skipped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .checks import check_translation, match_line_breaks
from .teacher import EndpointConfig, Judge, Teacher, run_closing


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in open(path, encoding="utf-8") if line.strip()}


async def _gather_candidates(teacher: Teacher, rows: list[dict], n: int, greedy: bool):
    async def one(r):
        tasks = [teacher.candidates(r["text"], r["lang"], n, temperature=1.0)]
        if greedy:
            tasks.append(teacher.translate(r["text"], r["lang"], temperature=0.0))
        res = await asyncio.gather(*tasks)
        cands = list(res[0])
        if greedy and res[1]:
            cands = list(dict.fromkeys([res[1]] + cands))
        return cands
    return await asyncio.gather(*(one(r) for r in rows))


def preselect(rows, teacher, scorer, keep_fraction, chunk, scored_path: Path | None = None):
    """Keep the sources whose T=1 sample beats greedy by the largest QE margin.

    With ``scored_path`` every scored source is appended there as it is done, so an
    interrupted run resumes where it stopped; ranking happens once all are scored."""
    done = set()
    scored = []
    if scored_path and scored_path.exists():
        for line in open(scored_path, encoding="utf-8"):
            x = json.loads(line)
            scored.append((x["delta"], x["row"]))
            done.add(x["row"]["id"])
    rows = [r for r in rows if r["id"] not in done]
    print(f"[preselect] {len(rows)} sources to score ({len(done)} already scored)")
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        async def both(r):
            return await asyncio.gather(teacher.translate(r["text"], r["lang"], 0.0),
                                        teacher.translate(r["text"], r["lang"], 1.0, seed=1))
        outs = run_closing(_run_all(both, part), teacher)
        srcs, hyps, idx = [], [], []
        for j, (g, s) in enumerate(outs):
            if g and s:
                srcs += [part[j]["text"]] * 2
                hyps += [g, s]
                idx.append(j)
        qe = scorer.score_qe(srcs, hyps) if srcs else []
        new = []
        for k, j in enumerate(idx):
            g_qe, s_qe = qe[2 * k], qe[2 * k + 1]
            new.append((g_qe - s_qe, {**part[j], "cached_candidates": list(outs[j]),
                                      "preselect_delta": round(g_qe - s_qe, 4)}))
        scored += new
        if scored_path:
            with open(scored_path, "a", encoding="utf-8") as f:
                for d, r in new:
                    f.write(json.dumps({"delta": d, "row": r}, ensure_ascii=False) + "\n")
        print(f"[preselect] {min(i + chunk, len(rows))}/{len(rows)}")
    # Rank within each language so no language is crowded out.
    by_lang = {}
    for delta, r in scored:
        by_lang.setdefault(r["lang"], []).append((delta, r))
    kept = []
    for lang, items in by_lang.items():
        items.sort(key=lambda x: -x[0])
        kept += [r for _, r in items[: max(1, int(len(items) * keep_fraction))]]
    return kept


async def _run_all(fn, items):
    return await asyncio.gather(*(fn(x) for x in items))


def apply_judge(selected: list[dict], judge: Judge, s: dict) -> tuple[list[dict], list[dict]]:
    """Rate QE-selected examples and apply the two-tier gate. Returns (kept, rejected)."""
    ratings = run_closing(_run_all(
        lambda x: judge.rate(x["source"], x["source_lang"], x["target"]), selected), judge)
    kept, rejected = [], []
    for x, rt in zip(selected, ratings):
        ok, x = judge_gate(x, rt, s)
        (kept if ok else rejected).append(x)
    return kept, rejected


def judge_gate(x: dict, rt: dict | None, s: dict) -> tuple[bool, dict]:
    """Two-tier gate: QE <= max_qe needs judge >= judge_min on every criterion; above that
    (up to max_qe_if_judge_perfect) only a perfect judge score keeps the example."""
    x = {**x, "judge": rt}
    mins = s["judge_min"] if x["qe"] <= s["max_qe"] else {k: 5 for k in s["judge_min"]}
    if rt is not None and all(rt[k] >= mins[k] for k in mins):
        return True, x
    return False, {**x, "reason": "judge_reject" if rt is not None else "judge_failed"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N sources (smoke test)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    from .prompt import set_prompt_style

    set_prompt_style(cfg.get("prompt_style"))
    s = cfg["synth"]
    work = Path(cfg["work_dir"])
    jcfg = dict(s["judge"])
    judge_on = jcfg.pop("enabled", True)
    # defer: write QE-selected candidates to synthetic_qe.jsonl and run the judge later
    # (``python -m socialmt.judge``), e.g. GPU job for teacher + MetricX, judge elsewhere.
    defer = jcfg.pop("defer", False) and judge_on
    out_path = work / s.get("output", "synthetic_qe.jsonl" if defer else "synthetic.jsonl")
    rej_path = work / "synthetic_rejected.jsonl"

    rows = _read_jsonl(work / "mono.jsonl")
    random.Random(0).shuffle(rows)
    if args.limit:
        rows = rows[: args.limit]
    done = _done_ids(out_path) | _done_ids(rej_path)
    pre = s.get("preselect", {})
    sel_path = work / "preselected.jsonl"
    need_preselect = pre.get("enabled") and not sel_path.exists()
    if pre.get("enabled") and sel_path.exists():
        rows = _read_jsonl(sel_path) + [r for r in rows if r["split"] != "train"]
    print(f"[synth] {len(rows)} sources ({len(done)} already done)")
    if not need_preselect and all(r["id"] in done for r in rows):
        return

    from .metricx import MetricX

    teacher = Teacher(EndpointConfig(**s["teacher"]))
    judge = Judge(EndpointConfig(**jcfg)) if judge_on and not defer else None
    scorer = MetricX(s["metricx_model"], batch_size=s.get("metricx_batch_size", 16),
                     max_batch=s.get("metricx_max_batch"))

    if need_preselect:
        train_rows = [r for r in rows if r["split"] == "train"]
        test_rows = [r for r in rows if r["split"] != "train"]  # never preselect the test set
        kept = preselect(train_rows, teacher, scorer, pre["keep_fraction"], s["chunk_size"],
                         work / "preselect_scored.jsonl")
        with open(sel_path, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rows = kept + test_rows
        print(f"[synth] after pre-selection: {len(rows)} sources")
    rows = [r for r in rows if r["id"] not in done]
    print(f"[synth] {len(rows)} sources left for best-of-N")

    n, chunk = s["num_samples"], s["chunk_size"]
    if s.get("bon_concurrency"):
        teacher.cfg.max_concurrency = s["bon_concurrency"]  # read when the worker loop binds
    stats = {"kept": 0, "no_valid_candidate": 0, "qe_too_high": 0, "judge_reject": 0}
    # Generation for the next chunk runs in a worker thread (its own event loop; the
    # teacher is only used there) while MetricX scores the current chunk, so the vLLM
    # server and the scorer share the GPU instead of taking turns.
    def generate(part):
        t0 = time.time()
        return run_closing(_gather_candidates(teacher, part, n, greedy=True), teacher), time.time() - t0

    chunks = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    pool = ThreadPoolExecutor(max_workers=1)
    pending = pool.submit(generate, chunks[0]) if chunks else None
    done_n = 0
    for ci, part in enumerate(chunks):
        t_wait = time.time()
        cands, t_gen = pending.result()
        t_wait = time.time() - t_wait
        if ci + 1 < len(chunks):
            pending = pool.submit(generate, chunks[ci + 1])
        t_score = time.time()
        for r, c in zip(part, cands):
            c[:0] = [x for x in r.pop("cached_candidates", []) if x and x not in c]
            if s.get("normalize_line_breaks", False):
                c[:] = list(dict.fromkeys(match_line_breaks(r["text"], x) for x in c))

        # Checks first: no point QE-scoring a candidate that dropped an @mention. For
        # *training data* we also require the soft invariants listed in
        # ``required_checks`` (default: emojis and hashtags kept), so the student learns
        # the invariants rather than the teacher's occasional slips.
        required = s.get("required_checks", ["emojis_ok", "hashtags_ok"])
        flat_src, flat_hyp, owner, soft = [], [], [], []
        for j, (r, c) in enumerate(zip(part, cands)):
            for h in c:
                chk = check_translation(r["text"], h, r["lang"])
                if chk.hard_pass and all(getattr(chk, k) for k in required):
                    flat_src.append(r["text"])
                    flat_hyp.append(h)
                    owner.append(j)
                    soft.append(chk.n_soft_fail)
        qe = scorer.score_qe(flat_src, flat_hyp) if flat_hyp else []
        best: dict[int, tuple[tuple[int, float], str, float]] = {}
        for j, h, q, sf in zip(owner, flat_hyp, qe, soft):
            # fewest remaining soft failures, then best MetricX-QE; the replication
            # (select_soft_first: false) selects on MetricX-QE alone, as TranslateGemma did.
            key = (sf, q) if s.get("select_soft_first", True) else (0, q)
            if j not in best or key < best[j][0]:
                best[j] = (key, h, q)

        selected, rejected = [], []
        for j, r in enumerate(part):
            base = {"id": r["id"], "source": r["text"], "source_lang": r["lang"], "origin": r["origin"],
                    "kind": r["kind"], "split": r["split"], "n_candidates": len(cands[j])}
            if "preselect_delta" in r:
                base["preselect_delta"] = r["preselect_delta"]
            if j not in best:
                rejected.append({**base, "reason": "no_valid_candidate"})
                stats["no_valid_candidate"] += 1
                continue
            _, hyp, q = best[j]
            # Two-tier QE gate: MetricX-QE is harsh on informal text, so a candidate with
            # max_qe < QE <= max_qe_if_judge_perfect survives only if the judge gives it
            # top marks on every criterion (two independent signals must agree).
            limit = s.get("max_qe_if_judge_perfect", s["max_qe"]) if judge_on else s["max_qe"]
            if q > limit:
                rejected.append({**base, "target": hyp, "qe": q, "reason": "qe_too_high"})
                stats["qe_too_high"] += 1
                continue
            selected.append({**base, "target": hyp, "qe": q})

        if judge and selected:
            selected, jrej = apply_judge(selected, judge, s)
            rejected += jrej
            stats["judge_reject"] += len(jrej)

        stats["kept"] += len(selected)
        with open(out_path, "a", encoding="utf-8") as f:
            for x in selected:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        with open(rej_path, "a", encoding="utf-8") as f:
            for x in rejected:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        done_n += len(part)
        print(f"[synth] {done_n}/{len(rows)} {stats} gen={t_gen:.0f}s wait={t_wait:.0f}s "
              f"score={time.time() - t_score:.0f}s", flush=True)
    pool.shutdown()


if __name__ == "__main__":
    main()
