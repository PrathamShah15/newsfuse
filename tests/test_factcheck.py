import pytest

from newsfuse.factcheck import FactChecker, names, numbers

SOURCES = [
    "Heavy rain flooded Kochi on Monday. About 200 people were evacuated from low-lying areas. "
    "Three people were injured when a wall fell.",
    "Officials in Kerala said 250 people were evacuated from low-lying areas. The airport did not reopen on Tuesday.",
    "Chief Minister Asha Menon visited the relief camps in Kochi. Damage may reach Rs 1.2 billion.",
]


@pytest.fixture(scope="module")
def checker():
    return FactChecker(SOURCES)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("3,500 homes", [3500]),
        ("two hundred people", [200]),
        ("twenty-one dead and twenty two hurt", [21, 22]),
        ("Rs 1.2 billion", [1.2e9]),
        ("five lakh voters", [500000]),
        ("a hundred cars", [100]),
        ("no one came", []),
        ("rose 3.5%", [3.5]),
        ("a $2bn deal and 40km of track", [2e9, 40]),
        ("a 3D model of COVID-19 by CIFAR10, 5", [5]),
        ("a 200-year-old bridge", [200]),
    ],
)
def test_numbers(text, want):
    assert [m.value for m in numbers(text)] == want


def test_names():
    assert [m.text for m in names("The mayor of New Delhi met Asha Menon on Friday.")] == [
        "New Delhi",
        "Asha Menon",
        "Friday",
    ]
    assert [m.text for m in names("Rescuers arrived. ")] == []
    assert [m.text for m in names("NASA said so.")] == ["NASA"]


def kinds(checker, sentence):
    return [f.kind for f in checker.check([sentence])]


@pytest.mark.parametrize(
    "sentence",
    [
        "Heavy rain flooded Kochi on Monday.",
        "Three people were injured when a wall fell.",
        "3 people were injured when a wall fell.",
        "Asha Menon visited the relief camps.",
        "Damage may reach Rs 1.2 billion.",
        "The airport did not reopen on Tuesday.",
    ],
)
def test_faithful_sentences_pass(checker, sentence):
    assert kinds(checker, sentence) == []


@pytest.mark.parametrize(
    ("sentence", "want"),
    [
        ("Heavy rain flooded Mumbai on Monday.", "unsupported"),
        ("Seven people were injured when a wall fell.", "unsupported"),
        ("200 people were injured when a wall fell.", "misplaced"),
        ("The airport did reopen on Tuesday.", "misplaced"),
        ("Heavy rain never flooded Kochi on Monday.", "misplaced"),
        ("Damage may reach Rs 1.2 million.", "unsupported"),
    ],
)
def test_errors_are_found(checker, sentence, want):
    assert want in kinds(checker, sentence)


def test_conflicting_sources(checker):
    (finding,) = checker.check(["About 200 people were evacuated from low-lying areas."])
    assert finding.kind == "conflict" and finding.sources == (0, 1) and "250" in finding.note


def test_same_place_and_day_is_not_a_conflict():
    sources = ["About 200 people were evacuated in Kochi on Monday.", "Three people were injured in Kochi on Monday."]
    assert FactChecker(sources).check([sources[0]]) == []


@pytest.mark.parametrize(
    "sentence",
    [
        "We present results on MNIST and CIFAR10, and on Labels.",
        "We introduce beta-VAE, a framework for 3D faces.",
        "Tests on Flickr8K, Flickr30k and Clothing-1M covered 5km.",
        "It didn't use NPSVM's kernel in 1,42,508 cases.",
        "Rock 'n' roll isn't dead, said O'Brien-Smith (aged 71).",
    ],
)
def test_a_copied_sentence_is_never_flagged(sentence):
    assert FactChecker([sentence, "Two unrelated words were 2D."]).check([sentence]) == []
