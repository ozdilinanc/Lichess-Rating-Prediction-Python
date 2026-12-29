"""Deney I için ZORUNLU minimum düzenleme (modelin çalışabilmesi için).

Yapılanlar (sunumda açıkça belirtilecek):
  1. Kategorik sütunlar tamsayı koduna çevrilir (alfabetik sırayla, veriden öğrenmeden).
  2. Kalan NaN değerler 0 ile doldurulur.
  3. Kimlik sütunları (game_id, player) ve serbest metin (opening) özellik olarak kullanılmaz.
Yapılmayanlar: ölçekleme, aykırı değer işleme, özellik seçimi, PCA, ayrıklaştırma, akıllı doldurma.
"""
import pandas as pd

RAW_CATEGORICAL = ["time_class", "result", "termination", "eco_family", "eco", "color"]
NOT_FEATURES = ["game_id", "player", "target", "opening"]


def raw_feature_cols(df: pd.DataFrame) -> list:
    """Deney I'in ham özellik listesi (hedef, kimlik ve serbest metin hariç)."""
    return [c for c in df.columns if c not in NOT_FEATURES]


def minimal_prep(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Kategorikleri tamsayıya çevirir, NaN'ı 0 yapar; target ve player sütunlarını korur."""
    out = df.copy()
    for c in RAW_CATEGORICAL:
        if c in feature_cols:
            cats = sorted(out[c].dropna().astype(str).unique())
            out[c] = out[c].astype(str).map({v: i for i, v in enumerate(cats)}).fillna(-1).astype(int)
    out[feature_cols] = out[feature_cols].astype(float).fillna(0.0)
    return out


def minimal_prep_pair(df_train: pd.DataFrame, df_test: pd.DataFrame, feature_cols: list):
    """Eğitim ve testi AYNI kategori sözlüğüyle çevirir (aksi halde kodlar iki tarafta kayar).

    Sözlük yalnızca kategori adlarından kurulur, hedef bilgisi içermez; bu yüzden sızıntı değildir.
    """
    both = minimal_prep(pd.concat([df_train, df_test]), feature_cols)
    return both.iloc[:len(df_train)], both.iloc[len(df_train):]
