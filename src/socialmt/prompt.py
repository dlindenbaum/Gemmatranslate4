"""The single translation prompt used for data generation, training, eval and inference.

Lesson from TranslateGemma (arXiv:2601.09012, Sec. 5.2): the model is trained with one
fixed prompt, that same prompt is used for evaluation, and users are told to use it
for inference. The prompt below keeps TranslateGemma's Figure-3 wording and structure
(role line with language name + code, "Produce only the ... translation, without any
additional explanations or commentary", three newlines, then the text) and adds one
register sentence for social media / communications.

Rendering lesson from Gemma 4 (gemma.ai/tuning, verified against chat_template.jinja):
12B / 26B-A4B / 31B append an *empty thought block* to the generation prompt in
non-thinking mode, but do NOT include it when rendering a finished assistant turn.
Rendering training examples as a full conversation would therefore train on a prefix
that never occurs at inference. We always render the prompt with
``add_generation_prompt=True`` (exactly the inference prefix) and append the target
plus ``<turn|>`` ourselves.
"""

from __future__ import annotations

from typing import Any

from .languages import AUTO, language_name, normalize_code

TARGET_LANG = "English"
TARGET_CODE = "en"

# Gemma 4 end-of-turn token (id 106). Generation must stop on it (and on <eos>).
END_OF_TURN = "<turn|>"

_REGISTER = (
    "The text is a social media post or informal message: keep its tone, slang, humor, "
    "sarcasm, profanity level and emotional intensity, and keep @mentions, #hashtags, "
    "URLs, emojis and line breaks exactly as they are."
)


def build_prompt(text: str, source_lang: str | None = AUTO) -> str:
    """Return the user-turn text for translating ``text`` into English."""
    code = normalize_code(source_lang)
    name = language_name(code)
    text = text.strip()
    if name is None:  # unknown / mixed source language
        return (
            f"You are a professional translator into {TARGET_LANG} ({TARGET_CODE}). "
            "Your goal is to accurately convey the meaning and nuances of the original text, "
            "which may mix several languages, while adhering to "
            f"{TARGET_LANG} grammar, vocabulary, and cultural sensitivities. {_REGISTER} "
            f"Produce only the {TARGET_LANG} translation, without any additional explanations "
            f"or commentary. Please translate the following text into {TARGET_LANG}:\n\n\n{text}"
        )
    return (
        f"You are a professional {name} ({code}) to {TARGET_LANG} ({TARGET_CODE}) translator. "
        f"Your goal is to accurately convey the meaning and nuances of the original {name} "
        f"text while adhering to {TARGET_LANG} grammar, vocabulary, and cultural sensitivities. "
        f"{_REGISTER} Produce only the {TARGET_LANG} translation, without any additional "
        f"explanations or commentary. Please translate the following {name} text into "
        f"{TARGET_LANG}:\n\n\n{text}"
    )


def build_messages(text: str, source_lang: str | None = AUTO) -> list[dict[str, Any]]:
    # TranslateGemma uses no system turn; we do the same. Adding a system turn would
    # also change how Gemma 4 renders the conversation start.
    return [{"role": "user", "content": build_prompt(text, source_lang)}]


def render_generation_prompt(tokenizer, messages: list[dict[str, Any]]) -> str:
    """Render ``messages`` exactly as Gemma 4 sees them at inference (non-thinking)."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def render_completion(target: str) -> str:
    """Training target: the translation followed by Gemma 4's end-of-turn token."""
    return target.strip() + END_OF_TURN
