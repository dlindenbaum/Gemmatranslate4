import pytest

from socialmt.languages import language_name, normalize_code
from socialmt.prompt import build_prompt


def test_prompt_follows_translategemma_shape():
    p = build_prompt("hola", "es-MX")
    assert p.startswith("You are a professional Mexican Spanish (es-MX) to English (en) translator.")
    assert "Produce only the English translation, without any additional explanations or commentary." in p
    assert p.endswith("into English:\n\n\nhola")


def test_auto_prompt():
    p = build_prompt("hola what's up", None)
    assert "may mix several languages" in p and p.endswith("\n\n\nhola what's up")


def test_language_codes():
    assert normalize_code("pt_BR") == "pt-BR"
    assert language_name("de-AT") == "German"
    assert language_name("auto") is None
    with pytest.raises(KeyError):
        language_name("xx")
