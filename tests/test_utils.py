from tokenizer.utils import get_stats, merge


def test_get_stats():

    tokens = [1, 2, 1, 2, 3]

    expected = {
        (1, 2): 2,
        (2, 1): 1,
        (2, 3): 1
    }

    assert get_stats(tokens) == expected


def test_empty_stats():

    assert get_stats([]) == {}


def test_single_token_stats():

    assert get_stats([1]) == {}


def test_accumulated_stats():

    counts = get_stats([1, 2, 1])

    get_stats([1, 2], counts)

    assert counts == {
        (1, 2): 2,
        (2, 1): 1
    }


def test_merge():

    tokens = [1, 2, 1, 2, 3]

    assert merge(tokens, (1, 2), 256) == [
        256, 256, 3
    ]


def test_overlapping_merge():

    tokens = [1, 1, 1]

    assert merge(tokens, (1, 1), 256) == [
        256, 1
    ]


def test_merge_missing_pair():

    tokens = [1, 2, 3]

    assert merge(tokens, (4, 5), 256) == tokens


def test_merge_empty():

    assert merge([], (1, 2), 256) == []