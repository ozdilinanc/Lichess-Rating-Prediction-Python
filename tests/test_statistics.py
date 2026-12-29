import math
import numpy as np
import pandas as pd
from src.analysis.statistics import (describe_numeric, chi_square_cramers_v,
                                     data_audit, correlation_tables, attribute_types)


def test_describe_median_and_iqr():
    d = describe_numeric(pd.DataFrame({"x": [1, 2, 3, 4, 100]}))
    assert d.loc["x", "median"] == 3
    assert d.loc["x", "iqr"] == 2
    assert d.loc["x", "mean"] == 22
    assert d.loc["x", "skew"] > 1


def test_cramers_v_perfect_association():
    df = pd.DataFrame({"a": ["u"] * 50 + ["v"] * 50, "b": ["p"] * 50 + ["q"] * 50})
    r = chi_square_cramers_v(df, "a", "b")
    assert math.isclose(r["cramers_v"], 1.0, abs_tol=1e-9)
    assert r["p"] < 0.001


def test_data_audit_counts_duplicate_and_nan():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan, 1000.0], "y": [1, 2, 3, 4, 5]})
    df = pd.concat([df, df.iloc[[1]]], ignore_index=True)  # planted duplicate row
    a = data_audit(df)
    assert a["duplicate_rows"] == 2
    assert a["columns"].loc["x", "missing"] == 1
    assert a["columns"].loc["x", "outliers_iqr"] >= 1


def test_correlation_tables_shapes():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": [4, 3, 2, 1]})
    corr, cov = correlation_tables(df)
    assert corr.shape == cov.shape == (3, 3)
    assert math.isclose(corr.loc["a", "b"], 1.0) and math.isclose(corr.loc["a", "c"], -1.0)


def test_attribute_types():
    df = pd.DataFrame({"n": [1.5, 2.5, 3.5], "bin": [True, False, True], "cat": ["a", "b", "a"]})
    t = attribute_types(df)
    assert t.loc["n", "type"] == "numeric" and t.loc["bin", "type"] == "binary"
    assert t.loc["cat", "type"] == "nominal"


def test_iqr_outliers_train_bounds_counts_zero_after_train_clipping():
    from src.analysis.statistics import iqr_outliers_train_bounds
    rng = np.random.default_rng(0)
    x = pd.Series(np.r_[rng.exponential(1.0, 1000), rng.exponential(1.0, 250) * 3])
    train = pd.Series([True] * 1000 + [False] * 250)
    q1, q3 = x[train].quantile([0.25, 0.75])
    clipped = x.clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))      # eğitim sınırlarıyla kırpıldı
    z = (clipped - clipped[train].mean()) / clipped[train].std()      # sonra ölçeklendi
    df = pd.DataFrame({"z": z})
    assert iqr_outliers_train_bounds(df, train)["z"] == 0             # eğitim sınırları: doğru
