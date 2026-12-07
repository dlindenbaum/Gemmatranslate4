"""Loaders that turn public datasets into uniform records.

Monolingual record (to be translated by the teacher):
    {"id", "text", "lang", "origin"}
Parallel record (human translation, used as-is, cf. TranslateGemma Sec. 2.2):
    {"id", "source", "target", "source_lang", "origin"}
Eval record:
    {"id", "source", "reference", "source_lang", "origin", "doc_id"}

All loaders are registered in ``LOADERS`` and enabled from ``configs/data.yaml``.
"""

from __future__ import annotations

import glob
import gzip
import hashlib
import html
import json
import os
import re
import unicodedata
from typing import Callable, Iterable, Iterator

from .languages import normalize_code

LOADERS: dict[str, Callable[..., Iterator[dict]]] = {}


def register(name: str):
    def deco(fn):
        LOADERS[name] = fn
        return fn
    return deco


# ---------------------------------------------------------------- text hygiene ---

_WS_RE = re.compile(r"[ \t ​]+")


def clean_text(text: str) -> str:
    text = html.unescape(text or "")
    text = unicodedata.normalize("NFC", text).replace("﻿", "").replace("\r\n", "\n")
    text = "\n".join(_WS_RE.sub(" ", ln).strip() for ln in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def norm_key(text: str) -> str:
    """Key for exact/near-exact dedup and train/test decontamination."""
    t = re.sub(r"https?://\S+|@\w+", "", text.lower())
    t = re.sub(r"[\W_]+", "", t)
    return hashlib.sha1(t.encode()).hexdigest()


def _hf_file(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")


def _rid(origin: str, *parts) -> str:
    return origin + ":" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


# ------------------------------------------------------------- monolingual social ---

@register("tweet_sentiment_multilingual")
def tweet_sentiment_multilingual(languages: Iterable[str] = ("arabic", "french", "german",
                                 "hindi", "italian", "portuguese", "spanish"),
                                 splits: Iterable[str] = ("train", "validation")) -> Iterator[dict]:
    """cardiffnlp/tweet_sentiment_multilingual: tweets, usernames anonymised to @user."""
    codes = {"arabic": "ar", "english": "en", "french": "fr", "german": "de", "hindi": "hi",
             "italian": "it", "portuguese": "pt", "spanish": "es"}
    repo = "cardiffnlp/tweet_sentiment_multilingual"
    for lang in languages:
        for split in splits:
            path = _hf_file(repo, f"data/{lang}/{split}.jsonl")
            with open(path, encoding="utf-8") as f:
                for i, line in enumerate(f):
                    text = json.loads(line)["text"]
                    yield {"id": _rid("tsm", lang, split, i), "text": text,
                           "lang": codes[lang], "origin": "tweet_sentiment_multilingual"}


@register("tweet_topic_multilingual")
def tweet_topic_multilingual(configs: Iterable[str] = ("es", "ja", "gr")) -> Iterator[dict]:
    """cardiffnlp/tweet_topic_multilingual: tweets in Spanish, Japanese, Greek (+English)."""
    from datasets import load_dataset

    codes = {"es": "es", "ja": "ja", "gr": "el", "en": "en"}
    for cfg in configs:
        ds = load_dataset("cardiffnlp/tweet_topic_multilingual", cfg, split="train")
        for row in ds:
            yield {"id": _rid("ttm", cfg, row["id"]), "text": row["text"], "lang": codes[cfg],
                   "origin": "tweet_topic_multilingual"}


@register("weibo_senti_100k")
def weibo_senti_100k(max_rows: int | None = 30000) -> Iterator[dict]:
    """dirtycomputer/weibo_senti_100k: Chinese Weibo posts (with [emote] codes)."""
    import csv

    path = _hf_file("dirtycomputer/weibo_senti_100k", "weibo_senti_100k.csv")
    with open(path, encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if max_rows and i >= max_rows:
                break
            yield {"id": _rid("weibo", i), "text": row["review"], "lang": "zh-CN",
                   "origin": "weibo_senti_100k"}


@register("oasst2_prompts")
def oasst2_prompts(exclude_langs: Iterable[str] = ("en",)) -> Iterator[dict]:
    """OpenAssistant/oasst2 user messages: informal, multilingual, often questions or
    requests -- exactly the inputs that tempt a model to *answer* instead of translate."""
    from datasets import load_dataset

    excl = {normalize_code(c) for c in exclude_langs}
    for split in ("train", "validation"):
        for row in load_dataset("OpenAssistant/oasst2", split=split):
            lang = normalize_code(row.get("lang"))
            if row.get("role") != "prompter" or lang in excl or row.get("deleted"):
                continue
            yield {"id": _rid("oasst2", row["message_id"]), "text": row["text"], "lang": lang,
                   "origin": "oasst2"}


@register("jsonl_monolingual")
def jsonl_monolingual(paths: Iterable[str], text_field: str = "text",
                      lang_field: str = "lang") -> Iterator[dict]:
    """Your own data: JSONL lines with ``text`` and ``lang`` (``auto`` allowed)."""
    for pattern in paths:
        for path in sorted(glob.glob(os.path.expanduser(pattern))):
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    row = json.loads(line)
                    yield {"id": _rid("jsonl", path, i), "text": row[text_field],
                           "lang": normalize_code(row.get(lang_field)), "origin": os.path.basename(path)}


# ------------------------------------------------------------------ human parallel ---

@register("cmu_hinglish_dog")
def cmu_hinglish_dog() -> Iterator[dict]:
    """festvox/cmu_hinglish_dog: human-translated code-mixed Hinglish chat -> English."""
    from datasets import load_dataset

    for split in ("train", "validation"):
        for i, row in enumerate(load_dataset("festvox/cmu_hinglish_dog", split=split)):
            tr = row["translation"]
            yield {"id": _rid("hinglish", split, i), "source": tr["hi_en"], "target": tr["en"],
                   "source_lang": "hi-Latn", "origin": "cmu_hinglish_dog"}


@register("jsonl_parallel")
def jsonl_parallel(paths: Iterable[str], source_field: str = "source",
                   target_field: str = "target", lang_field: str = "source_lang") -> Iterator[dict]:
    """Your own human translations: JSONL with ``source``, ``target`` (English), ``source_lang``."""
    for pattern in paths:
        for path in sorted(glob.glob(os.path.expanduser(pattern))):
            with open(path, encoding="utf-8") as f:
                for i, line in enumerate(f):
                    row = json.loads(line)
                    yield {"id": _rid("jsonlp", path, i), "source": row[source_field],
                           "target": row[target_field],
                           "source_lang": normalize_code(row.get(lang_field)),
                           "origin": os.path.basename(path)}


# ----------------------------------------------------------------------- eval sets ---

@register("wmt24pp_social")
def wmt24pp_social(pairs: Iterable[str], domains: Iterable[str] = ("social",),
                   base_codes: bool = False) -> Iterator[dict]:
    """google/wmt24pp, *reversed* to xx->English.

    WMT24++ is English->55 languages; its ``social`` domain is Mastodon posts. We use the
    post-edited human translation as the source and the original English as the
    reference. Caveat: the source side is then professional translationese, cleaner than
    native posts, so pair it with the held-out native-source QE test set.
    Never train on this data (it carries a canary GUID for contamination detection).

    ``base_codes``: prompt with the base language code (``de`` rather than ``de-DE``), as
    the replication trains with base codes; ``group`` keeps the pair for reporting.
    """
    domains = set(domains)
    for pair in pairs:  # e.g. "en-de_DE"
        path = _hf_file("google/wmt24pp", f"{pair}.jsonl")
        variant = pair.split("-", 1)[1]
        lang = normalize_code(variant.split("_")[0] if base_codes else variant)
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["domain"] not in domains or row["is_bad_source"]:
                    continue
                yield {"id": _rid("wmt24pp", pair, row["document_id"], row["segment_id"]),
                       "source": row["target"], "reference": row["source"], "source_lang": lang,
                       "group": variant, "domain": row["domain"],
                       "origin": f"wmt24pp:{pair}", "doc_id": row["document_id"]}


# ------------------------------------------------------------------- replay (chat) ---

@register("smoltalk")
def smoltalk(configs: Iterable[str] = ("everyday-conversations", "smol-rewrite",
                                       "smol-constraints", "smol-summarize"),
             max_per_config: int = 2000, seed: int = 42) -> Iterator[dict]:
    """HuggingFaceTB/smoltalk general chat, used as replay data to keep instruction
    following (TranslateGemma Sec. 2.4 used 30% generic data; gemma.ai/tuning suggests
    5-15% replay for LoRA SFT)."""
    from datasets import load_dataset

    for cfg in configs:
        ds = load_dataset("HuggingFaceTB/smoltalk", cfg, split="train").shuffle(seed=seed)
        for i, row in enumerate(ds.select(range(min(max_per_config, len(ds))))):
            msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
            while msgs and msgs[-1]["role"] != "assistant":
                msgs.pop()
            if len(msgs) < 2:
                continue
            yield {"id": _rid("smoltalk", cfg, i), "task": "chat", "messages": msgs,
                   "origin": f"smoltalk:{cfg}"}
