import numpy as np
import pandas as pd
import pytest
from src.visualization import eda_plots as P


@pytest.fixture
def df():
    rng = np.random.default_rng(1)
    n = 400
    t = rng.normal(1600, 300, n)
    return pd.DataFrame({
        "target": t, "acc_mean": 70 + t / 100 + rng.normal(0, 3, n),
        "pct_blunder": np.clip(0.15 - t / 20000 + rng.normal(0, .02, n), 0, 1),
        "cp_loss_mean": 200 - t / 15 + rng.normal(0, 10, n),
        "time_mean_per_move": np.where(rng.random(n) < .1, np.nan, rng.gamma(2, 3, n)),
        "time_class": rng.choice(["Blitz", "Bullet", "Rapid", "Classical"], n),
        "eco": rng.choice(["A00", "B01", "C20", "D30"], n),
        "opening": rng.choice(["Opening A", "Opening B", "Opening C", "Opening D"], n),
    })


COLS = ["acc_mean", "pct_blunder", "cp_loss_mean", "target"]


@pytest.mark.parametrize("name,kwargs", [
    ("hist_grid", {"cols": COLS}), ("boxplot_grid", {"cols": COLS}),
    ("qq_grid", {"cols": COLS}), ("corr_heatmap", {"cols": COLS}),
    ("scatter_matrix", {"cols": COLS}), ("parallel_coords", {"cols": COLS}),
    ("treemap_openings", {}), ("bar_time_class", {}), ("missing_chart", {}),
])
def test_plot_creates_file(df, tmp_path, name, kwargs):
    out = tmp_path / f"{name}.png"
    getattr(P, name)(df, str(out), **kwargs)
    assert out.exists() and out.stat().st_size > 5000
