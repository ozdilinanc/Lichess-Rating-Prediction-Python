import numpy as np
import pandas as pd
from src.preprocessing.minimal import minimal_prep, RAW_CATEGORICAL, raw_feature_cols


def _df():
    return pd.DataFrame({
        "game_id": ["a", "b", "c"], "player": ["p1", "p2", "p3"], "target": [1500, 1600, 1700],
        "time_class": ["Blitz", "Bullet", "Blitz"], "result": ["win", "loss", "draw"],
        "termination": ["Normal", "Time forfeit", "Normal"], "eco_family": ["A", "B", "A"],
        "eco": ["A00", "B01", "A00"], "color": ["white", "black", "white"],
        "opening": ["x", "y", "x"], "acc_mean": [80.0, np.nan, 90.0], "loss_end": [np.nan, 0.1, 0.2],
        "pct_best": [0.3, 0.2, 0.4]})


def test_minimal_prep_no_nan_no_object_same_rows():
    df = _df()
    cols = raw_feature_cols(df)
    out = minimal_prep(df, cols)
    assert len(out) == len(df)
    assert out[cols].isna().sum().sum() == 0
    assert not any(out[cols].dtypes == object)


def test_identifiers_and_text_excluded_from_features():
    cols = raw_feature_cols(_df())
    for bad in ("game_id", "player", "target", "opening"):
        assert bad not in cols
    for c in RAW_CATEGORICAL:
        assert c in cols


def test_minimal_prep_keeps_target_and_player():
    out = minimal_prep(_df(), raw_feature_cols(_df()))
    assert {"target", "player"} <= set(out.columns)


def test_pair_uses_consistent_category_codes():
    from src.preprocessing.minimal import minimal_prep_pair
    tr = pd.DataFrame({"target": [1, 2], "player": ["a", "b"], "time_class": ["Blitz", "Rapid"], "x": [1.0, 2.0]})
    te = pd.DataFrame({"target": [3, 4], "player": ["c", "d"], "time_class": ["Rapid", "Bullet"], "x": [3.0, 4.0]})
    a, b = minimal_prep_pair(tr, te, ["time_class", "x"])
    # "Rapid" iki tarafta aynı kodu almalı
    assert a.loc[a.index[1], "time_class"] == b.loc[b.index[0], "time_class"]
    assert len(a) == 2 and len(b) == 2
