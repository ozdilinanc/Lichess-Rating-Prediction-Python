import numpy as np
import pandas as pd
import pytest
from src.data.split import player_split
from src.features.game_features import build_table
from src.models.pipelines import (build_preprocessor, run_ablation, CONT_COLS, CAT_COLS,
                                  model_feature_cols)


@pytest.fixture(scope="module")
def tables():
    df = build_table("DATA/samples/sample.pgn")
    return player_split(df, 0.2, 42)


def test_pipeline_step_order():
    pre = build_preprocessor(["scale", "encode", "pca", "impute", "outliers"])
    assert [n for n, _ in pre.steps] == ["encode", "impute", "outliers", "scale", "pca"]


def test_pipeline_fit_uses_train_only(tables):
    tr, te = tables
    pre = build_preprocessor(["encode", "impute", "scale"], {"scaler_kind": "minmax"})
    cols = model_feature_cols(tr)
    pre.fit(tr[cols], tr["target"])
    scaler = pre.named_steps["scale"].named_transformers_["num"]
    train_min = tr["acc_mean"].min()
    j = list(scaler.feature_names_in_).index("acc_mean")
    assert scaler.data_min_[j] == pytest.approx(train_min)


def test_full_pipeline_no_nan_and_consistent_shape(tables):
    tr, te = tables
    pre = build_preprocessor(["encode", "impute", "outliers", "scale", "bin", "select_corr", "pca"])
    cols = model_feature_cols(tr)
    a = pre.fit_transform(tr[cols], tr["target"])
    b = pre.transform(te[cols])
    assert a.shape[1] == b.shape[1] and a.shape[1] < len(cols) + 10
    assert not np.isnan(np.asarray(a)).any() and not np.isnan(np.asarray(b)).any()


def test_run_ablation_row_per_ladder_step(tables):
    tr, te = tables
    ladder = [("ham", []), ("encode+impute", ["encode", "impute"])]
    res = run_ablation(tr, te, ladder, cv=False)
    assert list(res["name"]) == ["ham", "encode+impute"]
    assert res["rmse"].notna().all()


def test_run_ablation_accepts_per_row_params(tables):
    tr, te = tables
    ladder = [("göstergesiz", ["encode", "impute"], {"impute_indicator": False}),
              ("göstergeli", ["encode", "impute"], {"impute_indicator": True})]
    res = run_ablation(tr, te, ladder, cv=False)
    assert res.loc[1, "n_features"] > res.loc[0, "n_features"]      # gösterge sütunları eklendi


def test_encode_opening_step_runs_first_and_adds_eco_rating(tables):
    tr, te = tables
    steps = ["encode", "impute", "encode_opening"]
    pre = build_preprocessor(steps)
    assert [n for n, _ in pre.steps][0] == "encode_opening"
    cols = model_feature_cols(tr, steps)
    assert "eco" in cols and "player" in cols
    a = pre.fit_transform(tr[cols], tr["target"])
    b = pre.transform(te[cols])
    assert "eco_rating" in a.columns and "player" not in a.columns and list(a.columns) == list(b.columns)


def test_model_feature_cols_excludes_eco_without_opening_step(tables):
    tr, _ = tables
    assert "eco" not in model_feature_cols(tr) and "player" not in model_feature_cols(tr)


def test_run_ablation_with_encode_opening(tables):
    tr, te = tables
    res = run_ablation(tr, te, [("açılış", ["encode", "impute", "encode_opening"])], cv=False)
    assert res["mae"].notna().all()


def test_unknown_step_name_raises():
    with pytest.raises(ValueError):
        build_preprocessor(["encode", "enocde_opening"])
