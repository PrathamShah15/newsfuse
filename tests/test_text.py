import pytest

from newsfuse.text import content_tokens, split_sentences


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("One. Two! Three?", ["One.", "Two!", "Three?"]),
        ("Dr. Rao met Mr. Bose. They spoke.", ["Dr. Rao met Mr. Bose.", "They spoke."]),
        ("It rose 3.5 percent. Then it fell.", ["It rose 3.5 percent.", "Then it fell."]),
        ("He works for the U.S. Army. She does not.", ["He works for the U.S. Army.", "She does not."]),
        ("J. K. Rowling wrote it.", ["J. K. Rowling wrote it."]),
        ("\u201cStop.\u201d He left.", ["\u201cStop.\u201d", "He left."]),
        ("See Smith et al. The rest follows.", ["See Smith et al. The rest follows."]),
        ("Title line\nBody text here.", ["Title line", "Body text here."]),
        ("", []),
    ],
)
def test_split(text, want):
    assert split_sentences(text) == want


def test_content_tokens_drop_stop_words_and_stem():
    assert content_tokens("The rivers were flooding in Kochi") == ["river", "flood", "kochi"]
