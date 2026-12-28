import pytest

from src.docs import (
    is_label,
    is_noise,
    join_lines,
    pack,
    page_lines,
    split_sections,
    vocabulary,
)


def test_noise():
    for s in ["PRESSURE", "1215", "Figure 10-72. Engine pressure ratio indications.", "  "]:
        assert is_noise(s), s
    assert not is_noise("Compressor Section")


def test_labels():
    assert is_label("Inner cone")
    assert not is_label("failed. [Figure 2-49]")
    assert not is_label("1. Hydromechanical,")
    assert not is_label("After the decision has been made to remove an engine, the")


def test_page_label_must_match():
    text = "10-45\nCompressor Section\nMaintenance of the compressor"
    assert page_lines(text, "10-45") == ["Compressor Section", "Maintenance of the compressor"]
    with pytest.raises(ValueError):
        page_lines(text, "10-46")


def test_split_at_headings_including_wrapped_ones():
    headings = [
        ("General Procedures for Engine Removal & Installation", "A > General Procedures"),
        ("Compressor Section", "B > Compressor Section"),
    ]
    body = "After the decision has been made to remove an engine, the"
    lines = [
        "end of A.",
        "General Procedures for Engine Removal &",
        "Installation",
        body,
        "Compressor Section",
        "Inner cone",  # figure label
        "Maintenance of the compressor is one of",
    ]
    assert split_sections(lines, headings, "A") == [
        ("A", ["end of A."]),
        ("A > General Procedures", [body]),
        ("B > Compressor Section", ["Maintenance of the compressor is one of"]),
    ]


def test_hyphen_kept_unless_the_joined_word_is_known():
    vocab = vocabulary(["deterioration in engine performance", "resultant deterio-"])
    assert "deterio" not in vocab
    assert join_lines(["resultant deterio-", "ration in"], vocab) == "resultant deterioration in"
    assert join_lines(["the high-", "pressure spool"], vocab) == "the high-pressure spool"


def test_pack_keeps_sentences_whole():
    assert pack("One two three. Four five six. Seven eight.", max_words=6) == [
        "One two three. Four five six.",
        "Seven eight.",
    ]
    assert pack("  ") == []
