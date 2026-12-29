"""Grafik stili: doğrulanmış varsayılan palet (dataviz referans paleti, açık mod).

- Kategorik: sabit sırada, döndürülmez. Üçten fazla seri gereken yerde sıralı ton kullanıyoruz.
- Sıralı büyüklük: tek ton (mavi) açıktan koyuya. Sapma: mavi <-> kırmızı, orta nötr gri.
- İnce çizgiler, sakin ızgara, birincil/ikincil mürekkep ayrı.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_STEPS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_STEPS)
DIV_CMAP = LinearSegmentedColormap.from_list("div_bluered", ["#257de0", "#efefef", "#ec4647"])
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
ORDINAL_4 = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # 4 sıralı bant (en açık adım 250)


def apply():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "regular",
        "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.5, "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "legend.frameon": False,
    })
