import pandas as pd
from src.data.split import player_split


def _df():
    return pd.DataFrame({"player": [f"p{i % 200}" for i in range(1000)], "x": range(1000)})


def test_no_player_overlap():
    tr, te = player_split(_df(), 0.2, 42)
    assert set(tr.player) & set(te.player) == set()


def test_split_sizes():
    tr, te = player_split(_df(), 0.2, 42)
    frac = te.player.nunique() / (tr.player.nunique() + te.player.nunique())
    assert abs(frac - 0.2) < 0.02
    assert len(tr) + len(te) == 1000


def test_split_deterministic():
    a, _ = player_split(_df(), 0.2, 42)
    b, _ = player_split(_df(), 0.2, 42)
    assert list(a.index) == list(b.index)
