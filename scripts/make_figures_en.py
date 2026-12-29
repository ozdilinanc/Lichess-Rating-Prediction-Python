"""English, annotated figures for the rebuilt presentation.

Usage:
  python scripts/make_figures_en.py            # fast figures (no model training)
  python scripts/make_figures_en.py --model    # also retrain Experiment I RF (~5 min) for
                                               # predicted-vs-actual plot and feature importances
Outputs: outputs/figures_en/*.png, outputs/tables/en_*.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import squarify
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, ".")
from src.analysis.similarity import distance_matrix  # noqa: E402
from src.visualization import style as S  # noqa: E402

OUT = "outputs/figures_en/"
TAB = "outputs/tables/"
RAW = "DATA/interim/features_raw.parquet"
os.makedirs(OUT, exist_ok=True)
S.apply()
plt.rcParams.update({"axes.titlesize": 13, "axes.labelsize": 11, "xtick.labelsize": 10,
                     "ytick.labelsize": 10, "font.size": 11})
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", S.INK, S.INK2

NAMES = {
    "loss_opening": "Opening loss (first 20 plies)", "time_mean_per_move": "Time per move",
    "opp_cp_loss_mean": "Opponent avg. centipawn loss", "eco": "Opening code (ECO)",
    "cp_loss_mean": "Avg. centipawn loss", "eval_volatility": "Eval volatility",
    "num_plies": "Game length (plies)", "loss_middle": "Middlegame loss", "loss_end": "Endgame loss",
    "opp_pct_best": "Opponent best-move rate", "cp_loss_median": "Median centipawn loss",
    "pct_excellent": "Excellent-move rate", "pct_good": "Good-move rate", "pct_best": "Best-move rate",
    "acc_median": "Median accuracy", "acc_mean": "Avg. accuracy", "acc_harmonic": "Harmonic accuracy",
    "pct_blunder": "Blunder rate", "opp_pct_blunder": "Opponent blunder rate",
    "weighted_loss": "Context-weighted loss", "blunders_when_ahead": "Blunders while ahead",
    "pct_mistake": "Mistake rate", "pct_inaccuracy": "Inaccuracy rate", "opp_acc_mean": "Opponent avg. accuracy",
    "time_pressure_share": "Time-pressure share", "time_control_base": "Base time",
    "time_increment": "Increment", "time_class": "Time class", "result": "Result",
    "termination": "Termination", "eco_family": "Opening family", "color": "Colour", "target": "Rating",
}


def save(fig, name):
    fig.savefig(OUT + name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT + name)


def note(ax, text, xy, xytext, **kw):
    ax.annotate(text, xy=xy, xytext=xytext, textcoords="data", fontsize=10.5, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1), **kw)


def rating_hist(df):
    y = df["target"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    counts, edges, _ = ax.hist(y, bins=np.arange(600, 3250, 50), color=BLUE, edgecolor="white", linewidth=0.6)
    ax.set_xlabel("Rating (Elo)")
    ax.set_ylabel("Number of rows")
    ax.axvline(y.mean(), color=INK, lw=1.2, ls="--")
    ax.text(y.mean() + 30, counts.max() * 1.02, f"mean {y.mean():.0f}", fontsize=10.5, color=INK)
    i1500 = np.searchsorted(edges, 1500, side="right") - 1
    note(ax, "Spike at 1500:\nevery new account\nstarts here", (1525, counts[i1500]), (2250, counts.max() * 0.80))
    note(ax, "Floor: rating\ncannot drop\nbelow 600", (625, counts[0] + 200), (640, counts.max() * 0.55))
    ax.set_ylim(0, counts.max() * 1.12)
    save(fig, "rating_hist.png")


def skew_panels(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    specs = [("pct_blunder", "Blunder rate (share of a player's moves)", np.linspace(0, 0.4, 41),
              "RIGHT-skewed (skew +1.49)", "long tail →", 0.62),
             ("acc_mean", "Avg. accuracy (%)", np.linspace(55, 100, 46),
              "LEFT-skewed (skew −0.68)", "← long tail", 0.30),
             ("time_mean_per_move", "Time per move (seconds, axis cut at 40)", np.linspace(0, 40, 41),
              "RIGHT-skewed (skew +5.34)", "long tail →\n(max 545 s)", 0.62)]
    for ax, (c, label, bins, head, tail, tx) in zip(axes, specs):
        x = df[c].dropna()
        ax.hist(x[(x >= bins[0]) & (x <= bins[-1])], bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
        ax.axvline(x.mean(), color=ORANGE, lw=2, label=f"mean = {x.mean():.3g}")
        ax.axvline(x.median(), color=INK, lw=2, ls="--", label=f"median = {x.median():.3g}")
        ax.set_title(head, fontweight="bold")
        ax.set_xlabel(label)
        ax.set_ylabel("Number of rows")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
        ax.legend(fontsize=9.5, loc="upper right" if c != "acc_mean" else "upper left", frameon=True)
        ax.text(tx, 0.45, tail, transform=ax.transAxes, fontsize=11, color=INK, ha="center")
    fig.tight_layout()
    save(fig, "skew_panels.png")


def time_box(df):
    x = df["time_mean_per_move"].dropna()
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    up = q3 + 1.5 * iqr
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.boxplot(x.clip(upper=60), orientation="horizontal", widths=0.4, patch_artist=True, whis=1.5,
               boxprops=dict(facecolor="#cce3fd", edgecolor=BLUE, lw=1.5), medianprops=dict(color=INK, lw=2),
               whiskerprops=dict(color="#777777", lw=1.3), capprops=dict(color="#777777", lw=1.3),
               flierprops=dict(marker="o", markersize=3, markerfacecolor=ORANGE, markeredgecolor="none", alpha=0.35))
    ax.axvline(up, color=ORANGE, lw=1.5, ls="--")
    ax.set_xlim(0, 62)
    ax.set_yticks([])
    ax.set_xlabel("Time per move (seconds, axis cut at 60)")
    # box = middle 50 %
    ax.annotate("", xy=(q1, 1.3), xytext=(q3, 1.3), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.3))
    ax.text((q1 + q3) / 2, 1.34, f"BOX = middle 50% of rows\nQ1 {q1:.1f} s … Q3 {q3:.1f} s  (IQR = {iqr:.1f})",
            ha="center", va="bottom", fontsize=9.5, color=INK)
    note(ax, f"median {med:.1f} s", (med, 0.8), (med + 2, 0.58), ha="left")
    note(ax, "whisker: last value\ninside the fence", (up - 0.3, 1.0), (24, 1.42), ha="left")
    ax.text(up + 0.6, 0.53, f"upper fence\nQ3 + 1.5 × IQR\n= {up:.1f} s", ha="left", fontsize=9.5, color=ORANGE)
    ax.text(47, 1.25, f"OUTLIERS (orange dots)\n{int((x > up).sum()):,} rows, up to {int(x.max())} s\nreal slow games → clip, keep",
            ha="center", fontsize=9.5, color=INK)
    ax.set_ylim(0.45, 1.75)
    save(fig, "time_box.png")


def redundancy_heatmap(df):
    cols = ["target", "acc_mean", "pct_blunder", "cp_loss_mean", "weighted_loss"]
    c = df[cols].corr()
    labels = [NAMES[k] for k in cols]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(c.values, cmap=S.DIV_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(cols)), labels)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=10.5,
                    color="white" if abs(c.values[i, j]) > 0.7 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "redundancy_heatmap.png")


def treemap(df):
    g = (df.groupby("opening")["target"].agg(["size", "mean"]).sort_values("size", ascending=False).head(20))
    vmin, vmax = g["mean"].min(), g["mean"].max()
    cmap = S.SEQ_CMAP
    colors = [cmap((m - vmin) / (vmax - vmin) * 0.85 + 0.1) for m in g["mean"]]

    def short(name):
        name = name.replace("Defense", "Def.").replace("Variation", "Var.").replace("Queen's Pawn Game", "QP Game")
        name = name.replace("Four Knights Game", "Four Knights")
        return name if len(name) <= 20 else name[:19] + "…"
    labels = [f"{short(n)}\n{m:.0f}" for n, m in zip(g.index, g["mean"])]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    squarify.plot(sizes=g["size"], label=labels, color=colors, ax=ax, pad=False,
                  text_kwargs=dict(fontsize=9.5), bar_kwargs=dict(edgecolor="white", linewidth=2))
    for t, m in zip(ax.texts, g["mean"]):
        t.set_color("white" if (m - vmin) / (vmax - vmin) > 0.45 else INK)
    ax.axis("off")
    save(fig, "treemap.png")
    g.to_csv(TAB + "en_treemap.csv")


def similarity(df):
    d = df.dropna(subset=["acc_mean", "time_mean_per_move"]).sample(1000, random_state=42)
    d = d.sort_values("target").reset_index(drop=True)
    num = ["acc_mean", "pct_best", "pct_blunder", "cp_loss_mean", "weighted_loss",
           "eval_volatility", "time_mean_per_move", "num_plies", "opp_acc_mean"]
    raw = d[num].to_numpy(float)
    z = (raw - raw.mean(0)) / raw.std(0)
    D = distance_matrix(z, "euclidean")
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    im = ax.imshow(D, cmap=S.SEQ_CMAP, aspect="auto", vmax=np.quantile(D, 0.99))
    ax.grid(False)
    ticks = [0, 250, 500, 750, 999]
    ax.set_xticks(ticks, [f"{d.target[i]:.0f}" for i in ticks])
    ax.set_yticks(ticks, [f"{d.target[i]:.0f}" for i in ticks])
    ax.set_xlabel("Games sorted by rating (Elo)")
    ax.set_ylabel("Games sorted by rating (Elo)")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Euclidean distance (z-scored)")
    save(fig, "similarity_real.png")


def before_after(df):
    proc = pd.read_parquet("DATA/processed/features_processed.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    x = df["time_mean_per_move"].dropna()
    ax.hist(x[x <= 60], bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    ax.set_title(f"Before: time per move (s), skew {x.skew():.2f}")
    ax.set_yticks([])
    ax = axes[1]
    col = "time_mean_per_move" if "time_mean_per_move" in proc.columns else None
    if col:
        y = proc[col].dropna()
        ax.hist(y, bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
        ax.set_title(f"After clipping + z-score, skew {y.skew():.2f}")
        top = ax.get_ylim()[1]
        ax.annotate("clipped values\npile up at the fence", xy=(y.max() - 0.03, top * 0.93),
                    xytext=(y.max() - 1.5, top * 0.78), fontsize=10, color=INK,
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    ax.set_yticks([])
    save(fig, "before_after_time.png")


def model_part(df):
    from src.data.split import player_split
    from src.models.experiment import make_model
    from src.preprocessing.minimal import minimal_prep_pair, raw_feature_cols
    tr, te = player_split(df)
    cols = raw_feature_cols(tr)
    tr, te = minimal_prep_pair(tr, te, cols)
    m = make_model().fit(tr[cols], tr["target"])
    pred = m.predict(te[cols])
    pd.DataFrame({"actual": te["target"].to_numpy(), "pred": pred}).to_parquet(TAB + "en_d1_preds.parquet")
    imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
    imp.to_csv(TAB + "en_d1_importance.csv", header=["importance"])
    print("MAE", np.mean(np.abs(te["target"].to_numpy() - pred)))
    pred_actual()


def pred_actual():
    p = pd.read_parquet(TAB + "en_d1_preds.parquet")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff"] + S.SEQ_STEPS)
    hb = ax.hexbin(p["actual"], p["pred"], gridsize=45, cmap=cmap, mincnt=1, extent=(600, 3000, 600, 3000))
    ax.plot([600, 3000], [600, 3000], color=INK, lw=1.2, ls="--")
    ax.text(1650, 2650, "dashed line =\nperfect prediction", fontsize=10, color=INK)
    note(ax, "strong players are\npredicted too low", (2500, 2000), (2150, 1150))
    note(ax, "weak players are\npredicted too high", (900, 1350), (650, 2350))
    ax.set_xlim(600, 3000)
    ax.set_ylim(600, 3000)
    ax.set_xlabel("Actual rating")
    ax.set_ylabel("Predicted rating")
    ax.grid(False)
    fig.colorbar(hb, ax=ax, shrink=0.85, label="games")
    save(fig, "pred_actual_d1.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    df = pd.read_parquet(RAW)
    funcs = {"rating": rating_hist, "skew": skew_panels, "box": time_box, "heat": redundancy_heatmap,
             "tree": treemap, "sim": similarity, "ba": before_after}
    for k, f in funcs.items():
        if not a.only or k in a.only.split(","):
            f(df)
    if a.model:
        model_part(df)
    elif a.only == "pa":
        pred_actual()
