from src.data import Vocabulary, batch, make_pairs


def test_holdout_is_unseen_but_all_its_words_are_known() -> None:
    train, held = make_pairs()
    assert (len(train), len(held)) == (160, 32)
    assert make_pairs(42) == (train, held)
    assert len({src for src, _ in train + held}) == 192
    assert ("i see a red cat", "tôi thấy một con mèo đỏ") in train + held
    for side in (0, 1):
        words = {w for pair in train for w in pair[side].split()}
        assert all(w in words for pair in held for w in pair[side].split())


def test_boundaries_and_unknown_tokens() -> None:
    vocab = Vocabulary(["mèo đỏ"])
    ids = vocab.encode("MÈO  đỏ")
    assert vocab.decode(ids + [3]) == "mèo đỏ"
    assert vocab.encode("fox") == [1, 3, 2]
    assert vocab.decode([1, 3, 2]) == "<unk>"


def test_independent_right_padding() -> None:
    pairs = [("red cat", "mèo"), ("cat", "mèo đỏ")]
    src, tgt = batch(pairs, Vocabulary(["red cat"]), Vocabulary(["mèo đỏ"]))
    assert src.shape == tgt.shape == (2, 4)
    assert src[1, 2:].tolist() == tgt[0, 2:].tolist() == [2, 0]
    assert src[0, -1] == tgt[1, -1] == 2
