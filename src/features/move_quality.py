"""Hamle kalitesi: eval -> kazanma olasılığı -> kayıp -> sınıf / doğruluk.

Kaynaklar: Lichess "Accuracy metric" sayfası (formüller), chess.com "How are
moves classified?" (kayıp bantları). Bantlar chess.com'dan Lichess olasılığına
uyarlanmıştır (chess.com olasılığı oyuncu rating'ine bağlıdır, Lichess'inki değil).
"""
import math

K = 0.00368208           # Lichess lojistik eğim sabiti
MATE_CP = 10000.0        # mat skoru centipawn karşılığı (bizim seçimimiz)

# (üst sınır, sınıf adı): kayıp (0-1 arası olasılık kaybı) bu sınıra kadar
BANDS = [(0.0, "best"), (0.02, "excellent"), (0.05, "good"),
         (0.10, "inaccuracy"), (0.20, "mistake")]
CLASSES = ["best", "excellent", "good", "inaccuracy", "mistake", "blunder"]


def cp_to_win_pct(cp: float) -> float:
    """Centipawn (hamle yapan taraf bakışı) -> kazanma olasılığı yüzdesi (0-100)."""
    return 50 + 50 * (2 / (1 + math.exp(-K * cp)) - 1)


def mate_to_cp(mate: int) -> float:
    """Mat skorunu (#n) çok büyük bir centipawn değerine çevirir (işaret korunur)."""
    return MATE_CP if mate >= 0 else -MATE_CP


def mover_win_pct(cp_white: float, is_white: bool) -> float:
    """Dosyadaki eval hep Beyaz bakışlıdır; Siyah için işareti çevirip olasılığı verir."""
    return cp_to_win_pct(cp_white if is_white else -cp_white)


def win_pct_loss(win_before: float, win_after: float) -> float:
    """Hamlenin olasılık kaybı (0-1). İyileşme 0 sayılır. Girdiler yüzde (0-100)."""
    return max(0.0, (win_before - win_after) / 100.0)


def classify_loss(loss: float) -> str:
    """Kaybı sınıfa çevirir: best / excellent / good / inaccuracy / mistake / blunder."""
    for upper, name in BANDS:
        if loss <= upper:
            return name
    return "blunder"


def move_accuracy(win_before: float, win_after: float) -> float:
    """Lichess hamle doğruluğu (%). Girdiler yüzde puan cinsinden olasılıklar."""
    return 103.1668 * math.exp(-0.04354 * (win_before - win_after)) - 3.1669
