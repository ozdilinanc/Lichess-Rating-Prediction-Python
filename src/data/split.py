"""Eğitim/test ayrımı OYUNCUYA göre yapılır: aynı oyuncu iki tarafa düşmez.

Aksi halde model oyuncuyu ezberler ve sonuç yapay yüksek çıkar (veri sızıntısı).
Sınırlama: aynı oyunun iki tarafı (Beyaz ve Siyah) farklı kümelere düşebilir.
Hedef (rating) doğrudan karışmaz ama oyunun ortak özellikleri paylaşılır.
"""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def player_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """(train, test) döndürür; `player` sütununa göre gruplanır."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, groups=df["player"]))
    return df.iloc[tr_idx], df.iloc[te_idx]
