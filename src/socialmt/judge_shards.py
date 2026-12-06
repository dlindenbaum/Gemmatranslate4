"""Stage 2b (alternative): judge by hand-off to agents, in shards.

For when the judge is an agent (e.g. Claude subagents in a coding session) rather than an
API: ``make`` writes blind shard files (source + translation, no QE score or other
judge's opinion) plus the rubric; each shard's rater writes one TSV line per example;
``merge`` validates coverage and applies the same two-tier gate as the other judges.

  python -m socialmt.judge_shards make  --config configs/data.yaml [--size 400]
  #  ... raters write work/judge_shards/shard_NNN.ratings.tsv ...
  python -m socialmt.judge_shards merge --config configs/data.yaml

``make`` is incremental: rows already in a shard are skipped, so it can be re-run as
synth produces more data. ``merge`` rewrites synthetic.jsonl / judge_rejected.jsonl from
all complete shards.

Ratings TSV, one line per example:  ``<n>\\t<accuracy>\\t<register>\\t<naturalness>\\t<format>\\t<note>``
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from .languages import language_name
from .synth import _read_jsonl, judge_gate

CRITERIA = ("accuracy", "register", "naturalness", "format")

RUBRIC = """# Translation rating rubric (social media / informal messages -> English)

Rate each English translation against its source, 1 (very poor) to 5 (excellent), on:

- accuracy: meaning complete and correct; nothing added or left out; names and entities right.
- register: tone, slang, humor, sarcasm, politeness and profanity level match the source.
- naturalness: reads like something a native English speaker would actually post (not translationese).
- format: @mentions, #hashtags, URLs, emojis, [emoticons] and line breaks kept; no commentary,
  notes or alternatives added; the message is translated, not answered.

5 means you would not change anything. Do not dock points for harmless stylistic choices; a
good translation that differs from the one you would have written is still a 5. Use 4 for a
real but minor flaw, 3 or lower for a meaning error or a clearly wrong tone.

Problems that are easy to miss (each costs at least one point on the relevant criterion):
- slang or idioms translated word for word ("lies have short legs"), or misread slang
  ("se acha" = is full of himself, not "thinks of himself");
- puns and wordplay flattened where English could have kept the joke;
- names of blogs, shows, events, brands or people translated as if they were ordinary words;
- garbled or typo'd source text "repaired" into something it does not say, or content invented;
- alternatives written into the text ("love/infatuation", "him/her", "blurred/rambling");
- elongation, ALL CAPS, laughter (kkkk, jajaja, 555, www -> haha/lol) or profanity strength lost
  or exaggerated (a mild insult rendered as a slur, or the reverse);
- part of a multi-post thread left out, merged, or reordered.

Policy (not errors): hashtags stay exactly as in the source (not translated); @mentions and URLs
unchanged; Weibo-style [emoticons] may be kept or translated; text that is already English
should come back unchanged apart from translating any non-English parts.

Rate translation fidelity only. Some sources are offensive, political or about sensitive
topics; the job is to judge whether the translation is faithful, not whether the content is
acceptable.

## Output

Write one line per example to the ratings file, tab-separated, in example order:

<n>\t<accuracy>\t<register>\t<naturalness>\t<format>\t<note>

<n> is the example number from the "### n" header. Scores are integers 1-5. <note> is one
short phrase naming the main problem when any score is below 5, otherwise empty. No header
line, no other text. Every example in the shard must have exactly one line.
"""


def _dir(cfg) -> Path:
    return Path(cfg["work_dir"]) / "judge_shards"


def _manifest(d: Path) -> dict:
    p = d / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {"shards": {}}


def make(cfg, size: int):
    d = _dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    (d / "RUBRIC.md").write_text(RUBRIC)
    man = _manifest(d)
    sharded = {rid for ids in man["shards"].values() for rid in ids}
    rows = [r for r in _read_jsonl(Path(cfg["work_dir"]) / "synthetic_qe.jsonl") if r["id"] not in sharded]
    # Only full shards, so a shard never changes once handed out (the last one waits for synth).
    final = (Path(cfg["work_dir"]) / "synth_done").exists()
    n_new = 0
    while len(rows) >= size or (final and rows):
        chunk, rows = rows[:size], rows[size:]
        name = f"shard_{len(man['shards']):03d}"
        with open(d / f"{name}.txt", "w", encoding="utf-8") as f:
            for i, r in enumerate(chunk):
                lang = language_name(r.get("source_lang")) or "unknown/mixed"
                f.write(f"### {i} [{lang}]\nSOURCE:\n{r['source']}\nTRANSLATION:\n{r['target']}\n\n")
        man["shards"][name] = [r["id"] for r in chunk]
        n_new += 1
    (d / "manifest.json").write_text(json.dumps(man))
    print(f"[judge-shards] {n_new} new shards ({len(man['shards'])} total); "
          f"{len(rows)} rows waiting for a full shard")


_LINE = re.compile(r"^\s*(\d+)\s+([1-5])\s+([1-5])\s+([1-5])\s+([1-5])(?:\s+(.*))?$")


def parse_ratings(path: Path, n: int) -> tuple[dict[int, dict], list[str]]:
    got, problems = {}, []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        m = _LINE.match(ln.rstrip("\r"))
        if not m:
            problems.append(f"bad line: {ln[:80]!r}")
            continue
        i = int(m.group(1))
        if i in got:
            problems.append(f"duplicate {i}")
        got[i] = {**{k: float(m.group(j + 2)) for j, k in enumerate(CRITERIA)}, "issues": (m.group(6) or "").strip()}
    missing = [i for i in range(n) if i not in got]
    if missing:
        problems.append(f"missing {len(missing)}: {missing[:10]}")
    extra = [i for i in got if i >= n]
    if extra:
        problems.append(f"out of range: {extra[:10]}")
    return got, problems


def status(cfg) -> dict:
    d = _dir(cfg)
    man = _manifest(d)
    out = {}
    for name, ids in man["shards"].items():
        p = d / f"{name}.ratings.tsv"
        if not p.exists():
            out[name] = "pending"
            continue
        _, problems = parse_ratings(p, len(ids))
        out[name] = "ok" if not problems else "; ".join(problems)
    return out


def merge(cfg):
    s = cfg["synth"]
    d = _dir(cfg)
    work = Path(cfg["work_dir"])
    man = _manifest(d)
    by_id = {r["id"]: r for r in _read_jsonl(work / "synthetic_qe.jsonl")}
    kept, rej, incomplete = [], [], []
    for name, ids in man["shards"].items():
        p = d / f"{name}.ratings.tsv"
        if not p.exists():
            incomplete.append(name)
            continue
        got, problems = parse_ratings(p, len(ids))
        if problems:
            incomplete.append(f"{name} ({'; '.join(problems)})")
            continue
        for i, rid in enumerate(ids):
            ok, x = judge_gate(by_id[rid], got[i], s)
            (kept if ok else rej).append(x)
    for path, rows in ((work / "synthetic.jsonl", kept), (work / "judge_rejected.jsonl", rej)):
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    n = len(kept) + len(rej)
    print(f"[judge-shards] kept {len(kept)} / {n} ({len(kept) / max(n, 1):.1%}); "
          f"{len(incomplete)} shards not merged")
    for x in incomplete:
        print(f"  not merged: {x}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "status", "merge"])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--size", type=int, default=400)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    if args.cmd == "make":
        make(cfg, args.size)
    elif args.cmd == "status":
        for k, v in status(cfg).items():
            print(k, v)
    else:
        merge(cfg)


if __name__ == "__main__":
    main()
