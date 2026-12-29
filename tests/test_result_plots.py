import numpy as np
import pandas as pd
from src.visualization import result_plots as R


def test_result_plots_create_files(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.normal(1600, 300, 500)
    pred = y + rng.normal(0, 150, 500)
    R.pred_vs_actual(y, pred, str(tmp_path / "a.png"), "t")
    R.residual_hist(y, pred, str(tmp_path / "b.png"), "t")
    R.importance_bar(["f1", "f2", "f3"], [0.5, 0.3, 0.2], str(tmp_path / "c.png"), "t")
    df = pd.DataFrame({"name": ["Deney I", "Deney II"], "mae": [180.0, 170.0], "rmse": [230.0, 215.0],
                       "r2": [0.2, 0.3], "train_seconds": [10.0, 8.0]})
    R.compare_bars(df, str(tmp_path / "d.png"), "t")
    for f in "abcd":
        assert (tmp_path / f"{f}.png").stat().st_size > 4000
