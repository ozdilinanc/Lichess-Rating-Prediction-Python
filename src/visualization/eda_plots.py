"""Veri tanıma grafikleri (ödev 5.2). Her fonksiyon (df, out_path, ...) alır ve PNG yazar."""
import math

import numpy as np
import pandas as pd
import squarify
from matplotlib import pyplot as plt
from scipy import stats

from src.visualization import style as S

S.apply()
BAND_LABELS = ["Q1 (düşük)", "Q2", "Q3", "Q4 (yüksek)"]


def _grid(n, ncols=3, h=2.6):
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, h * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes


def _save(fig, out):
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def hist_grid(df, out, cols):
    """Histogram: dağılım şekli, çarpıklık ve uç değerler."""
    fig, axes = _grid(len(cols))
    for ax, c in zip(axes, cols):
        ax.hist(df[c].dropna(), bins=40, color=S.CATEGORICAL[0], edgecolor="white", linewidth=0.4)
        ax.set_title(c)
    _save(fig, out)


def boxplot_grid(df, out, cols):
    """Boxplot: medyan, çeyrekler ve IQR dışı (aykırı) noktalar."""
    fig, axes = _grid(len(cols))
    for ax, c in zip(axes, cols):
        ax.boxplot(df[c].dropna(), orientation="horizontal", widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="#cce3fd", edgecolor=S.CATEGORICAL[0]),
                   medianprops=dict(color=S.INK, linewidth=1.5),
                   whiskerprops=dict(color=S.AXIS), capprops=dict(color=S.AXIS),
                   flierprops=dict(marker="o", markersize=2.5, markerfacecolor=S.CATEGORICAL[1],
                                   markeredgecolor="none", alpha=0.5))
        ax.set_yticks([])
        ax.set_title(c)
    _save(fig, out)


def qq_grid(df, out, cols):
    """Q-Q grafiği: noktalar çizgiye ne kadar yakınsa dağılım o kadar normaldir."""
    fig, axes = _grid(len(cols))
    for ax, c in zip(axes, cols):
        x = df[c].dropna()
        (osm, osr), (slope, intercept, _) = stats.probplot(x, dist="norm")
        ax.plot(osm, osr, ".", markersize=3, color=S.CATEGORICAL[0], alpha=0.5)
        ax.plot(osm, slope * np.asarray(osm) + intercept, color=S.INK2, linewidth=1)
        ax.set_title(c)
        ax.set_xlabel("teorik çeyreklik")
    _save(fig, out)


def corr_heatmap(df, out, cols):
    """Korelasyon ısı haritası: kırmızı pozitif, mavi negatif, gri sıfır."""
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(0.7 * len(cols) + 3, 0.65 * len(cols) + 2.5))
    im = ax.imshow(corr, cmap=S.DIV_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    if len(cols) <= 14:
        for i in range(len(cols)):
            for j in range(len(cols)):
                v = corr.iloc[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else S.INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Korelasyon matrisi")
    _save(fig, out)


def scatter_matrix(df, out, cols, n=3000):
    """Scatter plot matrisi: özellik çiftleri arasındaki ilişkiler (örnekleme ile)."""
    d = df[cols].dropna().sample(min(n, len(df)), random_state=42)
    k = len(cols)
    fig, axes = plt.subplots(k, k, figsize=(2.3 * k, 2.3 * k))
    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            ax = axes[i, j]
            ax.grid(False)
            if i == j:
                ax.hist(d[ci], bins=25, color=S.CATEGORICAL[0], edgecolor="white", linewidth=0.3)
            else:
                ax.scatter(d[cj], d[ci], s=3, alpha=0.25, color=S.CATEGORICAL[0], linewidths=0)
            ax.set_xticks([]) if i < k - 1 else ax.set_xlabel(cj)
            ax.set_yticks([]) if j > 0 else ax.set_ylabel(ci)
    _save(fig, out)


def parallel_coords(df, out, cols, target="target"):
    """Paralel koordinatlar: rating çeyreklerine göre ortalama profil (min-max ölçekli)."""
    d = df[list(dict.fromkeys(cols + [target]))].dropna().copy()
    d["band"] = pd.qcut(d[target], 4, labels=BAND_LABELS)
    feat = [c for c in cols if c != target]  # hedef eksen değil, çeyreklere ayırmak için kullanılır
    z = (d[feat] - d[feat].min()) / (d[feat].max() - d[feat].min())
    means = z.groupby(d["band"], observed=True).mean()
    fig, ax = plt.subplots(figsize=(1.6 * len(feat) + 2, 4))
    for color, (b, row) in zip(S.ORDINAL_4, means.iterrows()):
        ax.plot(range(len(feat)), row.values, marker="o", markersize=5, color=color, label=b,
                markeredgecolor="white", markeredgewidth=1)
    ax.set_xticks(range(len(feat)), feat, rotation=25, ha="right")
    ax.set_ylabel("ortalama (min-max ölçekli)")
    ax.set_title("Paralel koordinatlar: rating çeyreğine göre ortalama profil")
    ax.legend(title="Rating çeyreği", fontsize=8)
    _save(fig, out)


def treemap_openings(df, out, top=30, target="target"):
    """Tree-Map: alan = oyun sayısı, renk = o açılışı oynayanların ortalama rating'i."""
    g = df.groupby("opening").agg(n=("target", "size"), mean=(target, "mean")).nlargest(top, "n")
    norm = (g["mean"] - g["mean"].min()) / max(g["mean"].max() - g["mean"].min(), 1e-9)
    colors = [S.SEQ_CMAP(0.15 + 0.8 * v) for v in norm]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    labels = [f"{o[:26]}\n{int(m)}" for o, m in zip(g.index, g["mean"])]
    squarify.plot(sizes=g["n"], label=labels, color=colors, ax=ax, pad=False,
                  text_kwargs={"fontsize": 7, "color": S.INK})
    for p, t, v in zip(ax.patches, ax.texts, norm):
        p.set_edgecolor("white"); p.set_linewidth(2)
        t.set_color("white" if v > 0.55 else S.INK)   # koyu kutuda beyaz yazı (okunabilirlik)
    ax.axis("off")
    ax.set_title(f"En sık {top} açılış: alan = oyun sayısı, renk = ortalama rating (koyu = yüksek)")
    _save(fig, out)


def bar_time_class(df, out):
    """Bar grafiği: oyun türüne göre satır sayısı (sol) ve ortalama rating (sağ)."""
    g = df.groupby("time_class").agg(n=("target", "size"), mean=("target", "mean")).sort_values("n", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].bar(g.index, g["n"], color=S.CATEGORICAL[0], width=0.6)
    axes[0].set_title("Oyun türüne göre satır sayısı")
    axes[1].bar(g.index, g["mean"], color=S.CATEGORICAL[0], width=0.6)
    axes[1].set_title("Oyun türüne göre ortalama rating")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
    _save(fig, out)


def missing_chart(df, out):
    """Eksik değer grafiği: sütun başına eksik değer oranı (sadece eksiği olanlar)."""
    m = (df.isna().mean() * 100)
    m = m[m > 0].sort_values()
    fig, ax = plt.subplots(figsize=(6.5, max(2, 0.4 * len(m) + 1)))
    if len(m):
        ax.barh(m.index, m.values, color=S.CATEGORICAL[0], height=0.55)
    ax.set_xlabel("eksik oranı (%)")
    ax.set_title("Eksik değerler")
    ax.grid(axis="y", visible=False)
    _save(fig, out)
