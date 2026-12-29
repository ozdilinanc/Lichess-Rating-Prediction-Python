import numpy as np
import pandas as pd
import pytest
from src.preprocessing.cleaning import make_imputer, OutlierHandler, drop_duplicates_and_bots
from src.preprocessing.scaling import make_scaler, DecimalScaler, MADScaler
from src.preprocessing.discretize import Binner
from src.preprocessing.selection import CorrelationFilter, ImportanceSelector, ForwardSelector
from src.preprocessing.reduction import make_pca, stratified_sample


def test_scalers_fit_on_train_only():
    train = pd.DataFrame({"x": [0.0, 5.0, 10.0]})
    test = pd.DataFrame({"x": [20.0]})
    s = make_scaler("minmax").fit(train)
    assert float(np.asarray(s.transform(test))[0, 0]) == 2.0


def test_decimal_scaler_range_and_train_only():
    train = pd.DataFrame({"x": [-450.0, 20.0, 999.0]})
    s = DecimalScaler().fit(train)
    out = np.asarray(s.transform(train))
    assert np.abs(out).max() < 1
    assert np.isclose(np.asarray(s.transform(pd.DataFrame({"x": [2000.0]})))[0, 0], 2.0)


def test_mad_scaler_centers_on_train_mean():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    out = np.asarray(MADScaler().fit(train).transform(train))
    assert abs(out.mean()) < 1e-9


def test_outlier_iqr_bounds_from_train():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    h = OutlierHandler("iqr", 1.5).fit(train)
    out = np.asarray(h.transform(pd.DataFrame({"x": [100.0, -100.0, 3.0]}))).ravel()
    assert out[0] == 4 + 1.5 * 2 and out[1] == 2 - 1.5 * 2 and out[2] == 3.0


def test_outlier_zscore_clips():
    train = pd.DataFrame({"x": np.r_[np.zeros(99), 1.0]})
    h = OutlierHandler("zscore", 3.0).fit(train)
    assert np.asarray(h.transform(pd.DataFrame({"x": [1000.0]}))).ravel()[0] < 1000


def test_imputer_uses_train_median():
    train = pd.DataFrame({"x": [1.0, 3.0, 100.0]})
    imp = make_imputer("median").fit(train)
    out = np.asarray(imp.transform(pd.DataFrame({"x": [np.nan]})))
    assert out[0, 0] == 3.0


def test_drop_duplicates_and_bots():
    df = pd.DataFrame({"game_id": ["a", "a", "b"], "player": ["p", "p", "q"], "x": [1, 1, 2]})
    assert len(drop_duplicates_and_bots(df)) == 2


def test_correlation_filter_drops_duplicate_column():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    X = pd.DataFrame({"a": a, "a_copy": a * 2 + 1, "b": rng.normal(size=200)})
    f = CorrelationFilter(0.9).fit(X)
    out = f.transform(X)
    assert list(out.columns) == ["a", "b"]


def test_binner_equal_frequency_counts():
    X = pd.DataFrame({"x": np.arange(1000.0)})
    b = Binner("frequency", 5).fit(X)
    counts = pd.Series(np.asarray(b.transform(X)).ravel()).value_counts()
    assert counts.max() - counts.min() <= 2 and len(counts) == 5


def test_binner_width_and_smoothing_by_mean():
    X = pd.DataFrame({"x": [0.0, 1.0, 9.0, 10.0]})
    out = np.asarray(Binner("width", 2, smooth="mean").fit(X).transform(X)).ravel()
    assert np.allclose(out, [0.5, 0.5, 9.5, 9.5])


def test_importance_selector_picks_informative_column():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"signal": rng.normal(size=300), "noise": rng.normal(size=300)})
    y = 10 * X["signal"] + rng.normal(scale=0.1, size=300)
    sel = ImportanceSelector(1).fit(X, y)
    assert list(sel.transform(X).columns) == ["signal"]


def test_forward_selector_picks_informative_column():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"signal": rng.normal(size=300), "n1": rng.normal(size=300), "n2": rng.normal(size=300)})
    y = 5 * X["signal"] + rng.normal(scale=0.1, size=300)
    assert list(ForwardSelector(1).fit(X, y).transform(X).columns) == ["signal"]


def test_pca_components_reduce_features():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(300, 2))
    X = np.c_[base, base @ rng.normal(size=(2, 6)) + rng.normal(scale=0.01, size=(300, 6))]
    p = make_pca(0.95).fit(X)
    assert p.transform(X).shape[1] < X.shape[1]


def test_stratified_sample_keeps_proportions_and_reports_ratio():
    df = pd.DataFrame({"g": ["a"] * 800 + ["b"] * 200, "x": range(1000)})
    s, info = stratified_sample(df, "g", 0.1, seed=42)
    assert len(s) == 100 and (s.g == "a").sum() == 80
    assert info["reduction_ratio"] == pytest.approx(0.9)


def test_imputer_missing_indicator_keeps_missingness_signal():
    train = pd.DataFrame({"x": [1.0, np.nan, 3.0, 5.0], "y": [1.0, 2.0, 3.0, 4.0]})
    imp = make_imputer("median", indicator=True).fit(train)
    out = imp.transform(train)
    assert out.shape[1] == 3                          # x, y + x için eksiklik göstergesi
    assert out.filter(like="missingindicator").iloc[:, 0].tolist() == [0, 1, 0, 0]
    assert out["x"].isna().sum() == 0


def test_iqr_clipping_skips_zero_iqr_columns():
    # %80'i sıfır olan seyrek sütun: Q1 = Q3 = 0 -> kırpma sütunu sabite çevirmemeli
    import numpy as np
    import pandas as pd
    from src.preprocessing.cleaning import OutlierHandler
    X = pd.DataFrame({"sparse": np.r_[np.zeros(80), np.linspace(0.1, 0.9, 20)],
                      "normal": np.arange(100, dtype=float)})
    out = OutlierHandler("iqr", 1.5).fit_transform(X)
    assert out["sparse"].nunique() > 1
    assert out["sparse"].equals(X["sparse"])
