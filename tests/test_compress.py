import pytest

from newsfuse.compress import compress, compress_cluster
from tests.test_data import CLUSTER


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("However, the airport stayed open on Friday.", "The airport stayed open on Friday."),
        ("In this paper, we propose a method (called X) for parsing.", "We propose a method for parsing."),
        ("The dam is safe for now, officials said.", "The dam is safe for now, officials said."),
        ("The World Health Organization (WHO) sent staff.", "The World Health Organization (WHO) sent staff."),
        ("It was a very large flood [1, 2] in Kochi.", "It was a large flood in Kochi."),
        ("Then, he left.", "Then, he left."),
        ("The minister said the dam is safe.", "The minister said the dam is safe."),
    ],
)
def test_compress(before, after):
    assert compress(before) == after


def test_indices_are_kept():
    short = compress_cluster(CLUSTER)
    assert len(short) == len(CLUSTER) and short.doc_of == CLUSTER.doc_of
