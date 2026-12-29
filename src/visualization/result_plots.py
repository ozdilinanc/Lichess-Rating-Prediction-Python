"""Model sonuç grafikleri: tahmin-gerçek, hata dağılımı, özellik önemi, deney karşılaştırması."""
import numpy as np
from matplotlib import pyplot as plt

from src.visualization import style as S

S.apply()


def _save(fig, out):
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def pred_vs_actual(y, pred, out, title):
    """Gerçek ve tahmin edilen rating: noktalar köşegene ne kadar yakınsa o kadar iyi."""
    fig, ax = plt.subplots(figsize=(5.2, 5))
    idx = np.random.default_rng(42).choice(len(y), min(len(y), 6000), replace=False)
    ax.scatter(np.asarray(y)[idx], np.asarray(pred)[idx], s=4, alpha=0.2, color=S.CATEGORICAL[0], linewidths=0)
    lo, hi = min(np.min(y), np.min(pred)), max(np.max(y), np.max(pred))
    ax.plot([lo, hi], [lo, hi], color=S.INK2, linewidth=1)
    ax.set_xlabel("gerçek rating"); ax.set_ylabel("tahmin")
    ax.set_title(title)
    _save(fig, out)


def residual_hist(y, pred, out, title):
    """Hata (tahmin - gerçek) dağılımı; 0 etrafında simetrik ve dar olması iyi."""
    err = np.asarray(pred) - np.asarray(y)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.hist(err, bins=60, color=S.CATEGORICAL[0], edgecolor="white", linewidth=0.3)
    ax.axvline(0, color=S.INK2, linewidth=1)
    ax.set_xlabel("hata (tahmin - gerçek)"); ax.set_title(title)
    _save(fig, out)


def importance_bar(names, values, out, title, top=15):
    """Özellik önemi (en yüksek `top`)."""
    order = np.argsort(values)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(order) + 1.2))
    ax.barh([names[i] for i in order], [values[i] for i in order], color=S.CATEGORICAL[0], height=0.6)
    ax.set_title(title); ax.grid(axis="y", visible=False)
    _save(fig, out)


def compare_bars(df, out, title, metrics=("mae", "rmse")):
    """Deneyleri yan yana karşılaştırır. Her ölçüt ayrı panel (tek eksen, çift eksen yok)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(max(4.5, 1.1 * len(df)) * len(metrics) / 1.6 + 1, 4))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        ax.bar(df["name"], df[m], color=S.CATEGORICAL[0], width=0.6)
        ax.set_title(m.upper()); ax.tick_params(axis="x", rotation=40)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
        for i, v in enumerate(df[m]):          # eksen sıfırdan başlar; farkı değer etiketi gösterir
            ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7, color=S.INK2)
        ax.set_ylim(0, df[m].max() * 1.12)
    fig.suptitle(title, fontsize=11)
    _save(fig, out)
