import pandas as pd
import pytest
from src.features.opening_encoding import OpeningRatingEncoder


def _train():
    rows = [("C20", 1500)] * 2000 + [("B01", 1900)] * 2 + [("A00", 1000)] * 2000
    return pd.DataFrame(rows, columns=["eco", "target"])


def test_rare_opening_shrinks_toward_global_mean():
    tr = _train()
    enc = OpeningRatingEncoder(smoothing=20).fit(tr)
    g = tr["target"].mean()
    v = enc.transform(pd.DataFrame({"eco": ["B01"]}))[0]
    assert abs(v - g) < abs(1900 - g) * 0.2      # nadir açılış: genel ortalamaya yakın


def test_frequent_opening_stays_near_own_mean():
    enc = OpeningRatingEncoder(smoothing=20).fit(_train())
    assert enc.transform(pd.DataFrame({"eco": ["C20"]}))[0] == pytest.approx(1500, abs=15)


def test_unseen_opening_maps_to_global_mean():
    tr = _train()
    enc = OpeningRatingEncoder().fit(tr)
    assert enc.transform(pd.DataFrame({"eco": ["Z99"]}))[0] == pytest.approx(tr["target"].mean())


def test_transform_never_needs_target_column():
    enc = OpeningRatingEncoder().fit(_train())
    out = enc.transform(pd.DataFrame({"eco": ["C20", "A00"]}))   # hedef sütunu yok
    assert len(out) == 2


def test_oof_encoding_does_not_use_own_target():
    rows = [("X", 1000)] * 5 + [("X", 3000)]
    df = pd.DataFrame(rows, columns=["eco", "target"])
    df["player"] = [f"p{i}" for i in range(6)]
    enc = OpeningRatingEncoder(smoothing=0.0)
    out = enc.fit_transform_oof(df, n_splits=6)
    assert out[5] < 1500          # 3000'lik satırın kodu kendi hedefinden etkilenmemeli


# --- Pipeline adımı: OpeningTargetEncoder (Deney II'de "encode_opening") ---
from src.features.opening_encoding import OpeningTargetEncoder


def _xy():
    X = pd.DataFrame({"eco": ["X"] * 5 + ["Y"] * 5, "player": [f"p{i}" for i in range(10)], "a": range(10)})
    y = pd.Series([1000] * 4 + [3000] + [2000] * 5)
    return X, y


def test_step_replaces_eco_and_player_with_eco_rating():
    X, y = _xy()
    out = OpeningTargetEncoder(smoothing=0.0).fit_transform(X, y)
    assert list(out.columns) == ["a", "eco_rating"]


def test_step_fit_transform_is_out_of_fold():
    X, y = _xy()
    out = OpeningTargetEncoder(smoothing=0.0, n_splits=5).fit_transform(X, y)
    assert out["eco_rating"].iloc[4] != pytest.approx(1400)   # tüm-veri ortalaması değil (kendi hedefi yok)
    assert out["eco_rating"].iloc[4] == pytest.approx(1000)   # kendi katı dışındaki X satırları hep 1000


def test_step_transform_uses_full_training_map():
    X, y = _xy()
    enc = OpeningTargetEncoder(smoothing=0.0).fit(X, y)
    new = pd.DataFrame({"eco": ["X", "Z"], "player": ["q", "r"], "a": [0, 0]})
    out = enc.transform(new)
    assert out["eco_rating"].tolist() == pytest.approx([1400, y.mean()])
