import pytest

from backend.api.router_logic import (
    Mode,
    decide_mode,
    handle_memory_recall,
    is_greeting,
    is_memory_recall,
    is_memory_write,
    needs_gemini,
    strip_leading_greeting,
)


@pytest.mark.parametrize(
    "message,expected",
    [
        ("hi", Mode.CHAT),
        ("heyyy!", Mode.CHAT),
        ("thanks", Mode.CHAT),
        ("who are you?", Mode.CHAT),
        ("remember that my keyword is ASTRA-42", Mode.CHAT),
        ("what did I ask you to remember?", Mode.CHAT),
        ("which products does INSAT-3D provide?", Mode.KG),
        ("list all satellites", Mode.KG),
        ("how does rainfall estimation work?", Mode.RAG),
        ("compare INSAT-3D and Oceansat-2", Mode.RAG),
        ("explain SST", Mode.BOTH),
        ("tell me about INSAT-3D", Mode.BOTH),
        ("what is sea surface temperature", Mode.BOTH),
    ],
)
def test_decide_mode(message, expected):
    assert decide_mode(message) == expected


def test_decide_mode_kg_disabled_falls_back_to_rag(monkeypatch):
    monkeypatch.setenv("ENABLE_KG", "false")
    assert decide_mode("which products does INSAT-3D provide?") == Mode.RAG
    assert decide_mode("explain SST") == Mode.RAG
    # CHAT is unaffected
    assert decide_mode("hi") == Mode.CHAT


@pytest.mark.parametrize(
    "message,expected",
    [
        ("hi", False),
        ("remember that my name is Alex", False),
        ("which products does INSAT-3D provide?", False),
        ("explain how SST is retrieved", True),
        ("what is the difference between INSAT-3D and 3DR?", True),
        ("random open ended question", True),
    ],
)
def test_needs_gemini(message, expected):
    assert needs_gemini(message) == expected


def test_greeting_normalization():
    assert is_greeting("hiiii")
    assert is_greeting("Heyyy!")
    assert not is_greeting("hindi rainfall data")  # 'hi' prefix must not match
    assert strip_leading_greeting("hey, what is SST?") == "what is sst?"


def test_memory_write_and_recall_roundtrip():
    assert is_memory_write("remember that my test keyword is ASTRA-42")
    assert is_memory_recall("what is my test keyword?")

    history = [
        {"role": "user", "content": "remember that my test keyword is ASTRA-42"},
        {"role": "assistant", "content": "Got it!"},
    ]
    answer = handle_memory_recall("what is my test keyword?", history)
    assert answer is not None
    assert "ASTRA-42" in answer


def test_memory_recall_without_history():
    assert handle_memory_recall("what is my keyword?", []) is None
