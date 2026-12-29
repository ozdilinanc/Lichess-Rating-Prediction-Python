import math
import numpy as np
import pandas as pd
from src.models.experiment import make_model, run_experiment
from src.data.split import player_split


def _synthetic():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.normal(size=n)
    return pd.DataFrame({"player": [f"p{i % 120}" for i in range(n)], "x1": x,
                         "x2": rng.normal(size=n), "target": 1500 + 100 * x + rng.normal(scale=10, size=n)})


def test_make_model_fixed_config():
    m = make_model()
    assert m.n_estimators == 200 and m.min_samples_leaf == 2 and m.random_state == 42


def test_run_experiment_keys_and_ranges():
    tr, te = player_split(_synthetic(), 0.2, 42)
    r = run_experiment("syn", tr, te, None, ["x1", "x2"], cv=True)
    for k in ("name", "mae", "mse", "rmse", "r2", "train_seconds", "n_train",
              "n_features", "cv_mae_mean", "cv_mae_std"):
        assert k in r
    assert math.isfinite(r["r2"]) and r["r2"] > 0.5
    assert math.isclose(r["rmse"], math.sqrt(r["mse"]), rel_tol=1e-9)
    assert r["n_features"] == 2


def test_run_experiment_can_return_predictions_and_model():
    tr, te = player_split(_synthetic(), 0.2, 42)
    r = run_experiment("syn", tr, te, None, ["x1", "x2"], cv=False, return_model=True)
    assert len(r["_pred"]) == len(te)
    assert hasattr(r["_pipe"], "predict")
