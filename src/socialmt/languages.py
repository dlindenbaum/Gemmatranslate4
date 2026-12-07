"""Language code -> English name table.

Codes follow the TranslateGemma convention: ISO 639-1 (``es``) optionally with a
region (``es-MX``; ``_`` is normalised to ``-``). The special code ``auto`` means
"source language unknown / mixed", which is common for social media posts.
"""

from __future__ import annotations

AUTO = "auto"

LANGUAGES: dict[str, str] = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "az": "Azerbaijani",
    "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bs": "Bosnian",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "eo": "Esperanto", "es": "Spanish", "et": "Estonian",
    "eu": "Basque", "fa": "Persian", "fi": "Finnish", "fil": "Filipino",
    "fr": "French", "ga": "Irish", "gl": "Galician", "gu": "Gujarati",
    "ha": "Hausa", "he": "Hebrew", "hi": "Hindi", "hr": "Croatian",
    "hu": "Hungarian", "hy": "Armenian", "id": "Indonesian", "ig": "Igbo",
    "is": "Icelandic", "it": "Italian", "ja": "Japanese", "jv": "Javanese",
    "ka": "Georgian", "kk": "Kazakh", "km": "Khmer", "kn": "Kannada",
    "ko": "Korean", "ku": "Kurdish", "ky": "Kyrgyz", "lo": "Lao",
    "lt": "Lithuanian", "lv": "Latvian", "mk": "Macedonian", "ml": "Malayalam",
    "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "my": "Burmese",
    "ne": "Nepali", "nl": "Dutch", "no": "Norwegian", "pa": "Punjabi",
    "pl": "Polish", "ps": "Pashto", "pt": "Portuguese", "ro": "Romanian",
    "ru": "Russian", "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian",
    "so": "Somali", "sq": "Albanian", "sr": "Serbian", "sv": "Swedish",
    "sw": "Swahili", "ta": "Tamil", "te": "Telugu", "th": "Thai",
    "tl": "Tagalog", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu",
    "uz": "Uzbek", "vi": "Vietnamese", "yo": "Yoruba", "yue": "Cantonese",
    "zh": "Chinese", "zu": "Zulu", "la": "Latin", "lb": "Luxembourgish", "mt": "Maltese",
    "tt": "Tatar", "ba": "Bashkir", "be-tarask": "Belarusian", "sa": "Sanskrit",
    # Region / script variants that change the name we show the model.
    "pt-BR": "Brazilian Portuguese", "pt-PT": "European Portuguese",
    "zh-CN": "Simplified Chinese", "zh-TW": "Traditional Chinese",
    "zh-Hant": "Traditional Chinese", "zh-Hans": "Simplified Chinese",
    "es-MX": "Mexican Spanish", "fr-CA": "Canadian French",
    "sr-Cyrl": "Serbian (Cyrillic)", "sr-Latn": "Serbian (Latin)",
    "ar-EG": "Egyptian Arabic", "ar-SA": "Arabic",
    # Code-mixed varieties seen constantly on social media.
    "hi-Latn": "Hinglish (romanized Hindi-English)",
    "hi_en": "Hinglish (romanized Hindi-English)",
}


def normalize_code(code: str | None) -> str:
    if not code:
        return AUTO
    code = code.strip().replace("_", "-")
    if code.lower() == AUTO:
        return AUTO
    if code == "hi-en":  # cmu_hinglish_dog naming
        return "hi-Latn"
    return code


def language_name(code: str | None) -> str | None:
    """Return the English display name, or None for ``auto``.

    Unknown regional variants fall back to their base language
    (``de-AT`` -> German). Unknown base languages raise, mirroring the
    TranslateGemma chat template, so typos are caught at data-build time.
    """
    code = normalize_code(code)
    if code == AUTO:
        return None
    from .lang_names_extra import EXTRA_LANGUAGES

    for table in (LANGUAGES, EXTRA_LANGUAGES):
        if code in table:
            return table[code]
    base = code.split("-")[0].lower()
    for table in (LANGUAGES, EXTRA_LANGUAGES):
        if base in table:
            return table[base]
    raise KeyError(f"Unsupported language code: {code!r}")
