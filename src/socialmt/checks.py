"""Deterministic checks for social-media translations.

TranslateGemma added a Gemini-based *formatting filter* after QE selection to drop
outputs with formatting problems (Sec. 2.1), and its human eval found a Japanese->English
regression caused by *named-entity* mistranslation (Sec. 6). Social media adds its own
invariants. These checks run in three places:

* data filtering: drop teacher candidates that break hard invariants;
* evaluation: report pass rates for base vs fine-tuned;
* RL (optional): a penalty term in the reward.

A check is *hard* when failing it makes the translation unusable (dropped @mention or
URL, commentary, untranslated output). Soft checks are reported but do not filter.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field

import regex  # third-party `regex`: supports \p{...} classes

MENTION_RE = re.compile(r"(?<![\w@])@[\w.]+\w|(?<![\w@])@\w", re.UNICODE)
HASHTAG_RE = re.compile(r"(?<![\w#&])#\w+", re.UNICODE)
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMOJI_RE = regex.compile(r"\p{Extended_Pictographic}")
NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")

# Phrases that show the model talked *about* the translation instead of just giving it.
_COMMENTARY_PATTERNS = [
    r"^\s*(?:sure|certainly|of course|okay|ok)[,!.]?\s+(?:here|this)",
    r"^\s*here(?:'s| is| are)\s+(?:the|a|my|your)?\s*(?:english\s+)?translation",
    r"^\s*(?:\*\*)?(?:english\s+)?translation(?:\s+in english)?(?:\*\*)?\s*:",
    r"^\s*english\s*:",
    r"\n\s*(?:\*\*)?(?:note|notes|explanation|translator'?s note|literal translation)(?:\*\*)?\s*:",
    r"\((?:literally|lit\.|note|translator'?s note)[:,]?\s",
    r"\btranslated (?:from|as)\b",
    r"\bthis (?:text|post|tweet|message) (?:is|was) (?:written )?in\b",
]
COMMENTARY_RE = re.compile("|".join(_COMMENTARY_PATTERNS), re.IGNORECASE)

# Assistant-style openers: the model *answered* the post instead of translating it.
_ANSWER_PATTERNS = [
    r"^\s*(?:as an ai|i'm sorry,? but|i cannot|i can't help)",
    r"^\s*(?:great question|happy to help|i'd be happy to)",
]
ANSWER_RE = re.compile("|".join(_ANSWER_PATTERNS), re.IGNORECASE)

# Weibo/Bilibili-style bracketed emotes such as [哈哈]; ignored by the script check.
# "love/infatuation", "him/her": the teacher hedging between alternatives instead of choosing.
ALTERNATIVE_RE = re.compile(r"(?<![\w/])(?!and/or\b)[^\W\d_]{2,}/[^\W\d_]{2,}(?![\w/])", re.UNICODE)
BRACKET_EMOTE_RE = re.compile(r"\[[^\[\]\s]{1,8}\]")


def _strip_entities(text: str) -> str:
    for pat in (URL_RE, MENTION_RE, HASHTAG_RE, BRACKET_EMOTE_RE):
        text = pat.sub(" ", text)
    return text


def non_latin_letter_ratio(text: str) -> float:
    """Share of letters that are not Latin script (after removing @/#/URLs/emotes)."""
    letters = [c for c in _strip_entities(text) if c.isalpha()]
    if not letters:
        return 0.0
    non_latin = sum(1 for c in letters if "LATIN" not in unicodedata.name(c, ""))
    return non_latin / len(letters)


def _paragraphs(text: str) -> int:
    return len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()])


def _lines(text: str) -> int:
    return len([ln for ln in text.strip().splitlines() if ln.strip()])


@dataclass
class CheckResult:
    mentions_ok: bool = True
    urls_ok: bool = True
    hashtags_ok: bool = True
    emojis_ok: bool = True
    numbers_ok: bool = True
    lines_ok: bool = True
    no_commentary: bool = True
    not_answering: bool = True
    translated: bool = True
    length_ok: bool = True
    nonempty: bool = True
    details: dict = field(default_factory=dict)

    HARD = ("mentions_ok", "urls_ok", "no_commentary", "not_answering", "translated",
            "length_ok", "nonempty")

    @property
    def hard_pass(self) -> bool:
        return all(getattr(self, k) for k in self.HARD)

    @property
    def n_soft_fail(self) -> int:
        soft = ("hashtags_ok", "emojis_ok", "numbers_ok", "lines_ok")
        return sum(not getattr(self, k) for k in soft)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["hard_pass"] = self.hard_pass
        return d


def check_translation(source: str, output: str, source_lang: str | None = None) -> CheckResult:
    r = CheckResult()
    out = output.strip()
    src = source.strip()
    r.nonempty = bool(out)
    if not r.nonempty:
        r.translated = r.length_ok = False
        return r

    def missing(pat):
        need = Counter(m.group(0) for m in pat.finditer(src))
        have = Counter(m.group(0) for m in pat.finditer(out))
        return sorted((need - have).elements())

    miss_mentions = missing(MENTION_RE)
    miss_urls = missing(URL_RE)
    miss_tags = missing(HASHTAG_RE)
    r.mentions_ok = not miss_mentions
    r.urls_ok = not miss_urls
    r.hashtags_ok = not miss_tags

    src_emoji = Counter(EMOJI_RE.findall(src))
    out_emoji = Counter(EMOJI_RE.findall(out))
    # Order and exact repetition may legitimately change; dropping an emoji type may not.
    r.emojis_ok = set(src_emoji) <= set(out_emoji)

    src_nums = set(NUMBER_RE.findall(_strip_entities(src)))
    out_text = _strip_entities(out)
    r.numbers_ok = all(n in out_text or n.replace(",", ".") in out_text
                       or n.replace(".", ",") in out_text for n in src_nums)

    if _paragraphs(src) > 1:
        r.lines_ok = _paragraphs(out) == _paragraphs(src)
    elif _lines(src) > 1:
        r.lines_ok = _lines(out) == _lines(src)

    r.no_commentary = not COMMENTARY_RE.search(out)
    alts = ALTERNATIVE_RE.findall(URL_RE.sub(" ", out))
    if alts and not ALTERNATIVE_RE.search(URL_RE.sub(" ", src)):
        r.no_commentary = False
        r.details["alternatives"] = alts
    r.not_answering = not ANSWER_RE.search(out)

    # Untranslated / partially-translated check (only meaningful for non-Latin sources).
    src_ratio = non_latin_letter_ratio(src)
    out_ratio = non_latin_letter_ratio(out)
    r.translated = not (src_ratio > 0.5 and out_ratio > 0.25)

    # Length sanity: catches answering, rambling, truncation. Character ratio expected
    # range depends on script density (CJK -> English expands ~2-4x in characters).
    src_len = max(len(_strip_entities(src).strip()), 1)
    out_len = len(_strip_entities(out).strip())
    ratio = out_len / src_len
    dense = src_ratio > 0.5 and any(
        n in unicodedata.name(c, "") for c in src[:200] if c.isalpha()
        for n in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL"))
    lo, hi = (0.5, 8.0) if dense else (0.25, 3.5)
    r.length_ok = src_len < 12 or lo <= ratio <= hi

    r.details = {
        "missing_mentions": miss_mentions, "missing_urls": miss_urls,
        "missing_hashtags": miss_tags,
        "missing_emojis": sorted(set(src_emoji) - set(out_emoji)),
        "len_ratio": round(ratio, 3), "src_non_latin": round(src_ratio, 3),
        "out_non_latin": round(out_ratio, 3),
    }
    return r


def summarize(results: list[CheckResult]) -> dict[str, float]:
    """Pass rate (0-1) for every check over a list of results."""
    if not results:
        return {}
    keys = [k for k in CheckResult.__dataclass_fields__ if k != "details"]
    out = {k: sum(getattr(r, k) for r in results) / len(results) for k in keys}
    out["hard_pass"] = sum(r.hard_pass for r in results) / len(results)
    return out


_BLANK_LINES = re.compile(r"\n[ \t]*\n+")


def match_line_breaks(source: str, output: str) -> str:
    """Collapse blank lines the translator added when the source has none.

    Gemma 4 31B often turns single line breaks into paragraph breaks (``\\n`` ->
    ``\\n\\n``) in multi-line text; about 45% of best-of-N blobs in the replication pilot.
    """
    if "\n" in output and not _BLANK_LINES.search(source):
        return _BLANK_LINES.sub("\n", output)
    return output
