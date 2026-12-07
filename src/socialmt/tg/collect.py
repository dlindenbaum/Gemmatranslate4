"""Replication stage 1: source text for every language (TranslateGemma Sec. 2.1-2.4).

Writes into ``work_dir``:

* ``mono.jsonl``: monolingual MADLAD-400 sources for the teacher, per language a pool
  of ``pool_per_lang`` units. TranslateGemma sampled sources "across length buckets"
  and generated "both individual sentences and text blobs of up to 512 tokens"; here a
  share ``blob_fraction`` of each pool are multi-line blobs (consecutive lines of one
  document, 128-512 tokens) and the rest are single lines/sentences spread evenly over
  token-length buckets. Pre-selection then keeps the best ``keep_fraction`` of the pool.
* ``parallel.jsonl``: human translations from SMOL (SmolSent, SmolDoc) and GATITOS,
  xx->en (Sec. 2.2). TranslateGemma used these in SFT only, not in RL.
* ``replay.jsonl``: generic instruction data (SmolTalk), mixed at 30% (Sec. 2.4).
* ``eval_wmt24pp.jsonl``: WMT24++ (all four domains), reversed to xx->en (Sec. 5.1).

MADLAD-400 is read as a stream: only the first ``max_docs`` documents of the first
shard of each language are downloaded.

Example:
  python -m socialmt.tg.collect --config configs/tg/data.yaml
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from ..checks import non_latin_letter_ratio
from ..languages import language_name
from ..sources import LOADERS, _rid, clean_text, norm_key
from .langs import NON_LATIN, SYNTH_LANGS, WMT24PP_PAIRS

MADLAD_REPO = "allenai/MADLAD-400"
SENT_BUCKETS = [(4, 16), (16, 32), (32, 64), (64, 128), (128, 256)]
BLOB_BUCKETS = [(128, 256), (256, 512)]

_URL = re.compile(r"https?://|www\.|\S+@\S+\.\w+")
_SENT_END = re.compile(r"(?<=[.!?;。！？؟।።])\s+|(?<=[。！？])")
_REPEAT = re.compile(r"(.)\1{5,}")


# ------------------------------------------------------------------ MADLAD stream ---

def madlad_docs(lang: str, max_docs: int, shard: int = 0):
    from huggingface_hub import HfFileSystem

    path = f"datasets/{MADLAD_REPO}/data/{lang}/{lang}_clean_{shard:04d}.jsonl.gz"
    with HfFileSystem().open(path, "rb", block_size=8 << 20) as raw, \
            gzip.open(raw, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_docs:
                return
            yield json.loads(line)["text"]


def doc_lines(text: str) -> list[str]:
    # MADLAD stores line breaks as a literal backslash-n; web text is full of soft hyphens.
    text = text.replace("\\n", "\n").replace("\u00ad", "")
    return [clean_text(x) for x in text.split("\n")]


def good_unit(text: str, lang: str) -> bool:
    """Cheap filters: mostly letters, no URLs/e-mails, no character floods, right script."""
    if _URL.search(text) or _REPEAT.search(text):
        return False
    chars = [c for c in text if not c.isspace()]
    if len(chars) < 8:
        return False
    letters = sum(unicodedata.category(c)[0] in "LM" for c in chars)
    if letters / len(chars) < 0.6:
        return False
    if lang in NON_LATIN and non_latin_letter_ratio(text) < 0.6:
        return False
    return True


def split_sentences(line: str) -> list[str]:
    return [s.strip() for s in _SENT_END.split(line) if s.strip()]


def _bucket(n: int, buckets) -> int | None:
    for i, (lo, hi) in enumerate(buckets):
        if lo <= n < hi:
            return i
    return None


def sample_madlad(lang: str, pool: int, blob_fraction: float, max_docs: int, ntok, rng: random.Random,
                  exclude: set[str]) -> list[dict]:
    """One sentence and at most one blob per document, then even sampling over buckets."""
    sent_b = defaultdict(list)
    blob_b = defaultdict(list)
    seen = set(exclude)
    n_docs = 0
    for doc_i, text in enumerate(madlad_docs(lang, max_docs)):
        n_docs += 1
        lines = [ln for ln in doc_lines(text) if ln]
        if not lines:
            continue
        # Sentence-level unit: a whole line if short, else one of its sentences.
        units = []
        for ln in lines:
            units += [ln] if len(ln) < 400 else split_sentences(ln)
        units = [u for u in units if good_unit(u, lang)]
        if units:
            u = rng.choice(units)
            n = ntok(u)
            b = _bucket(n, SENT_BUCKETS)
            k = norm_key(u)
            if b is not None and k not in seen:
                seen.add(k)
                sent_b[b].append({"text": u, "n_tokens": n, "doc": doc_i})
        # Blob: consecutive good lines from a random start, up to a target length.
        good = [i for i, ln in enumerate(lines) if good_unit(ln, lang)]
        if len(good) >= 2:
            target = rng.randint(128, 512)
            start = rng.choice(good)
            parts, n = [], 0
            for ln in lines[start:]:
                if not good_unit(ln, lang):
                    break
                m = ntok(ln)
                if n + m > target:
                    break
                parts.append(ln)
                n += m + 1
            if len(parts) >= 2:
                blob = "\n".join(parts)
                n = ntok(blob)
                b = _bucket(n, BLOB_BUCKETS)
                k = norm_key(blob)
                if b is not None and k not in seen:
                    seen.add(k)
                    blob_b[b].append({"text": blob, "n_tokens": n, "doc": doc_i})
        if doc_i % 2000 == 0 and doc_i and _enough(sent_b, blob_b, pool, blob_fraction):
            break

    n_blob = int(round(pool * blob_fraction))
    picked = _even(blob_b, n_blob, rng) + _even(sent_b, pool - n_blob, rng)
    # top up from whatever is left if some buckets were short
    if len(picked) < pool:
        ids = {id(x) for x in picked}
        rest = [x for b in list(sent_b.values()) + list(blob_b.values()) for x in b if id(x) not in ids]
        rng.shuffle(rest)
        picked += rest[: pool - len(picked)]
    out = []
    for x in picked:
        kind = "blob" if "\n" in x["text"] and x["n_tokens"] >= BLOB_BUCKETS[0][0] else "sentence"
        out.append({"id": _rid("madlad", lang, x["text"]), "text": x["text"], "lang": lang,
                    "origin": "madlad", "kind": kind, "split": "train", "n_tokens": x["n_tokens"]})
    print(f"[collect] {lang}: {n_docs} docs read -> {len(out)} sources "
          f"(sent buckets {[len(sent_b[i]) for i in range(len(SENT_BUCKETS))]}, "
          f"blob buckets {[len(blob_b[i]) for i in range(len(BLOB_BUCKETS))]})")
    return out


def _enough(sent_b, blob_b, pool, blob_fraction) -> bool:
    """Stop reading once there are 3x as many candidates as needed and the common
    buckets are full. Long single sentences (128-256 tokens) are rare in web text, so
    waiting for every bucket would read the whole shard; _even tops up from the rest."""
    n_blob = pool * blob_fraction
    n_sent = pool - n_blob
    per_sent = n_sent / len(SENT_BUCKETS)
    per_blob = n_blob / len(BLOB_BUCKETS)
    return (sum(len(v) for v in sent_b.values()) >= 3 * n_sent
            and all(len(sent_b[i]) >= per_sent for i in range(len(SENT_BUCKETS) - 1))
            and all(len(blob_b[i]) >= per_blob for i in range(len(BLOB_BUCKETS))))


def _even(buckets: dict, n: int, rng: random.Random) -> list:
    """Sample ``n`` items as evenly as possible across buckets."""
    pools = {b: rng.sample(v, len(v)) for b, v in buckets.items() if v}
    out = []
    while len(out) < n and pools:
        for b in list(pools):
            if len(out) >= n:
                break
            out.append(pools[b].pop())
            if not pools[b]:
                del pools[b]
    return out


# ---------------------------------------------------------- SMOL / GATITOS (human) ---

def smol_files(subsets) -> dict[str, list[str]]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files("google/smol", repo_type="dataset")
    out = defaultdict(list)
    for f in files:
        sub, _, name = f.partition("/")
        if sub in subsets and name.endswith("_en.jsonl"):
            out[sub].append(name[: -len("_en.jsonl")])
    return out


def smol_parallel(subsets=("smolsent", "smoldoc", "gatitos"), languages=None):
    """xx->en human pairs. In the ``xx_en.jsonl`` files ``src``/``srcs`` hold the xx text
    and ``trg``/``trgs`` the English (GATITOS's ``sl``/``tl`` labels are swapped, the
    text is not)."""
    from huggingface_hub import hf_hub_download

    for sub, codes in smol_files(subsets).items():
        for code in sorted(codes):
            if code == "en" or (languages and code.split("-")[0] not in languages):
                continue
            try:
                language_name(code)
            except KeyError:
                print(f"[collect] skip {sub}/{code}: no language name")
                continue
            path = hf_hub_download("google/smol", f"{sub}/{code}_en.jsonl", repo_type="dataset")
            for i, line in enumerate(open(path, encoding="utf-8")):
                r = json.loads(line)
                if sub == "smolsent":
                    src, trg, kind = r["src"], r["trg"], "sentence"
                elif sub == "smoldoc":
                    seps = r.get("sep") or [" "] * len(r["srcs"])
                    src = "".join(s + (seps[j] if j < len(r["srcs"]) - 1 else "") for j, s in enumerate(r["srcs"]))
                    tseps = [" "] * len(r["trgs"])
                    trg = "".join(t + (tseps[j] if j < len(r["trgs"]) - 1 else "") for j, t in enumerate(r["trgs"]))
                    kind = "blob"
                else:  # gatitos: word / short phrase, first English alternative
                    src, trg, kind = r["src"], (r["trgs"] or [""])[0], "phrase"
                src, trg = clean_text(src), clean_text(trg)
                if src and trg and src != trg:
                    yield {"id": _rid(sub, code, i), "source": src, "target": trg, "source_lang": code,
                           "origin": f"{sub}:{code}", "kind": kind, "split": "train"}


# --------------------------------------------------------------------------- main ---

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/tg/data.yaml")
    ap.add_argument("--only", choices=["mono", "parallel", "replay", "eval"], nargs="*")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    c = cfg["collect"]
    work = Path(cfg["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(c.get("seed", 42))
    langs = c.get("languages") or SYNTH_LANGS
    only = set(args.only or ["mono", "parallel", "replay", "eval"])

    if "mono" in only:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(c["tokenizer"])
        ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
        out_path = work / "mono.jsonl"
        done = Counter(json.loads(l)["lang"] for l in open(out_path)) if out_path.exists() else Counter()
        with open(out_path, "a", encoding="utf-8") as f:
            for lang in langs:
                if done[lang]:
                    continue  # resumable per language
                rows = sample_madlad(lang, c["pool_per_lang"], c["blob_fraction"], c["max_docs"], ntok,
                                     random.Random(f"{c.get('seed', 42)}:{lang}"), set())
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()

    if "parallel" in only:
        h = c.get("human", {})
        n = Counter()
        hl = h.get("languages")  # null = every SMOL/GATITOS language
        with open(work / "parallel.jsonl", "w", encoding="utf-8") as f:
            for r in smol_parallel(h.get("subsets", ["smolsent", "smoldoc", "gatitos"]), hl):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n[r["origin"].split(":")[0]] += 1
        print(f"[collect] human parallel: {dict(n)}")

    if "replay" in only:
        rp = c["replay"]
        rows = list(LOADERS[rp.get("loader", "smoltalk")](**{k: v for k, v in rp.items() if k != "loader"}))
        rng.shuffle(rows)
        with open(work / "replay.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[collect] replay: {len(rows)}")

    if "eval" in only:
        e = cfg["eval"]
        n = Counter()
        with open(work / "eval_wmt24pp.jsonl", "w", encoding="utf-8") as f:
            for r in LOADERS["wmt24pp_social"](pairs=e.get("pairs") or WMT24PP_PAIRS, domains=e["domains"],
                                                   base_codes=True):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n[r["group"]] += 1
        print(f"[collect] eval: {sum(n.values())} segments over {len(n)} pairs")


if __name__ == "__main__":
    main()
