"""Stage 1: collect, clean, dedupe, decontaminate and sample source text.

TranslateGemma lessons applied here (arXiv:2601.09012, Sec. 2):
* bucket source segments by length and sample each bucket, so short and long inputs are
  both represented (they sampled 1M sources per pair before filtering);
* generate both single segments and longer "text blobs" (up to 512 tokens); here a blob
  is a thread of 2-5 posts in the same language joined by blank lines;
* keep human-translated parallel data for diversity (their SMOL/GATITOS; here
  code-mixed Hinglish chat and your own JSONL).

Outputs (in ``work_dir``):
  mono.jsonl          sources for the teacher, each with split=train|test, kind=single|thread
  parallel.jsonl      human parallel data (train only)
  passthrough.jsonl   English posts (identity targets: "already English -> unchanged")
  eval_wmt24pp.jsonl  reversed WMT24++ social-domain test set
  replay.jsonl        general chat replay data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

from .languages import AUTO, language_name
from .sources import LOADERS, clean_text, norm_key

LENGTH_BUCKETS = (0, 40, 80, 160, 320, 640, 1500)  # characters


def _load(spec: dict):
    spec = dict(spec)
    name = spec.pop("loader")
    spec.pop("enabled", None)
    return LOADERS[name](**spec)


def _ok_mono(text: str, min_chars: int, max_chars: int) -> bool:
    if not (min_chars <= len(text) <= max_chars):
        return False
    letters = sum(c.isalpha() for c in text)
    return letters >= 0.3 * len(text.replace(" ", ""))  # drop link-only / emoji-only posts


def _bucket(n: int) -> int:
    for i in range(len(LENGTH_BUCKETS) - 1):
        if n < LENGTH_BUCKETS[i + 1]:
            return i
    return len(LENGTH_BUCKETS) - 2


def stratified_sample(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Sample ``n`` rows spreading evenly over length buckets (TranslateGemma Sec. 2.1)."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[_bucket(len(r["text"]))].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    out: list[dict] = []
    keys = sorted(buckets)
    while len(out) < n and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(out) < n:
                out.append(buckets[k].pop())
    return out


def make_threads(rows: list[dict], n_threads: int, rng: random.Random,
                 min_posts: int = 2, max_posts: int = 5, max_chars: int = 1500) -> tuple[list[dict], set]:
    """Join same-language posts into multi-post 'threads' (TranslateGemma's text blobs)."""
    pool = rows[:]
    rng.shuffle(pool)
    threads, used = [], set()
    it = iter(pool)
    for _ in range(n_threads):
        k = rng.randint(min_posts, max_posts)
        posts = []
        for r in it:
            if sum(len(p["text"]) for p in posts) + len(r["text"]) > max_chars:
                continue
            posts.append(r)
            if len(posts) == k:
                break
        if len(posts) < min_posts:
            break
        used.update(p["id"] for p in posts)
        tid = hashlib.sha1("|".join(p["id"] for p in posts).encode()).hexdigest()[:16]
        threads.append({"id": f"thread:{tid}",
                        "text": "\n\n".join(p["text"] for p in posts), "lang": posts[0]["lang"],
                        "origin": posts[0]["origin"], "kind": "thread"})
    return threads, used


def write_jsonl(path: Path, rows) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    c = cfg["collect"]
    rng = random.Random(c.get("seed", 42))
    work = Path(cfg["work_dir"])
    work.mkdir(parents=True, exist_ok=True)

    # 1. Eval set first, so training data can be decontaminated against it.
    eval_rows = [r for spec in cfg["eval"]["sources"] if spec.get("enabled", True) for r in _load(spec)]
    for r in eval_rows:
        r["source"], r["reference"] = clean_text(r["source"]), clean_text(r["reference"])
    eval_keys = {norm_key(r["source"]) for r in eval_rows} | {norm_key(r["reference"]) for r in eval_rows}
    print(f"[collect] eval: {write_jsonl(work / 'eval_wmt24pp.jsonl', eval_rows)} segments")

    # 2. Monolingual social text.
    by_lang: dict[str, list[dict]] = defaultdict(list)
    seen = set(eval_keys)
    for spec in c["monolingual"]:
        if not spec.get("enabled", True):
            continue
        n0 = sum(map(len, by_lang.values()))
        for r in _load(spec):
            r["text"] = clean_text(r["text"])
            if not _ok_mono(r["text"], c["min_chars"], c["max_chars"]):
                continue
            try:
                language_name(r["lang"])
            except KeyError:  # unknown tag: keep the text, prompt as "unknown language"
                print(f"[collect] unknown language code {r['lang']!r} -> auto")
                r["lang"] = AUTO
            k = norm_key(r["text"])
            if k in seen:
                continue
            seen.add(k)
            by_lang[r["lang"]].append(r)
        print(f"[collect] {spec['loader']}: +{sum(map(len, by_lang.values())) - n0} posts")

    mono_out, cap = [], c["max_per_lang"]
    for lang, rows in sorted(by_lang.items()):
        if lang == "en":
            continue
        n_test = min(c["test_per_lang"], len(rows) // 10)
        sample = stratified_sample(rows, min(len(rows), cap + n_test), rng)
        test, rest = sample[:n_test], sample[n_test:]
        n_threads = int(len(rest) * c["thread_fraction"] / 3)  # ~3 posts per thread
        threads, used = make_threads(rest, n_threads, rng, max_chars=c["thread_max_chars"])
        singles = [r for r in rest if r["id"] not in used]
        for r in test:
            mono_out.append({**r, "kind": "single", "split": "test"})
        for r in singles + threads:
            mono_out.append({**r, "kind": r.get("kind", "single"), "split": "train"})
        print(f"[collect] {lang:>8}: {len(singles)} singles, {len(threads)} threads, {len(test)} test")
    print(f"[collect] mono: {write_jsonl(work / 'mono.jsonl', mono_out)} -> {work/'mono.jsonl'}")

    # 3. English posts for identity examples.
    en = by_lang.get("en", [])
    rng.shuffle(en)
    pt = [{"id": r["id"], "source": r["text"], "target": r["text"], "source_lang": "en",
           "origin": r["origin"]} for r in en[: c.get("passthrough_max", 300)]]
    print(f"[collect] passthrough: {write_jsonl(work / 'passthrough.jsonl', pt)}")

    # 4. Human parallel data.
    par = []
    for spec in c.get("parallel", []):
        if not spec.get("enabled", True):
            continue
        for r in _load(spec):
            r["source"], r["target"] = clean_text(r["source"]), clean_text(r["target"])
            if not r["source"] or not r["target"] or norm_key(r["source"]) in seen:
                continue
            seen.add(norm_key(r["source"]))
            par.append(r)
    rng.shuffle(par)
    par = par[: c.get("parallel_max", 3000)]
    print(f"[collect] parallel: {write_jsonl(work / 'parallel.jsonl', par)}")

    # 5. Replay (general chat).
    rep = [r for spec in c.get("replay", []) if spec.get("enabled", True) for r in _load(spec)]
    print(f"[collect] replay: {write_jsonl(work / 'replay.jsonl', rep)}")


if __name__ == "__main__":
    main()
