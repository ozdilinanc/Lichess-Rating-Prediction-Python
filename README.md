# Lichess maç analizinden rating tahmini (Veri Madenciliği projesi)

Bandırma Onyedi Eylül Üniversitesi, Bilgisayar Mühendisliği, Veri Madenciliği 2026-2027 Güz. Ders sorumlusu: Dr. Öğr. Üyesi Bahar Milani. Öğrenci: Ehad İnanç Özdil (2211504011), bireysel proje.

**Problem:** Regresyon. Bir oyuncunun tek bir Lichess oyunundaki hamle kalitesi, saat kullanımı ve açılışından o oyundaki Glicko-2 rating'ini tahmin etmek.
**Algoritma:** Random Forest Regression (200 ağaç, `min_samples_leaf=2`, `random_state=42`). Tüm deneylerde aynı.

**Veri:** Lichess açık veri tabanı, Aralık 2019, standart rated oyunlar (PGN, CC0). Kaynak: https://database.lichess.org/ (`lichess_db_standard_rated_2019-12.pgn.zst`).
Ham dosya 93 GB. `scripts/run_sampling.py` ondan tek geçişte 100.000 oyunluk düzgün rastgele (rezervuar) örnek seçer (`DATA/interim/sample_100k.pgn`, 303 MB). Bu örnek ve ondan üretilen tablolar boyutları nedeniyle bu pakette yok. Pakette 476 oyunluk küçük bir örnek var: `DATA/samples/sample.pgn`.

## Teslim içeriği nerede?
| Ödevin istediği | Dosya |
|---|---|
| Rapor | `reports/Lichess_Rating_Report_EN.pdf` (Word hali: `.docx`) |
| Sunum | `reports/Lichess_Rating_Presentation_EN.pptx` (26 slayt) |
| Orijinal veri seti ve kaynak bağlantısı | `DATA/interim/sample_100k.pgn` (303 MB, pakette yok), https://database.lichess.org/ |
| Ön işlenmiş veri seti | `DATA/processed/features_processed.parquet` (nihai Deney II hattının çıktısı, 21 MB, pakette yok) |
| Ham özellik tablosu | `DATA/interim/features_raw.parquet` (200.000 satır x 36 sütun, pakette yok) |
| Kaynak kod | `src/`, `scripts/`, testler `tests/` (94 test) |
| Kütüphaneler / gereksinimler | `requirements.txt` |
| İstatistiksel analiz sonuçları | `outputs/tables/stats_raw_*.csv`, `stats_proc_*.csv`, `proc_vs_raw.csv` |
| Görselleştirmeler | `outputs/figures/eda_raw_*.png`, `eda_proc_*.png`, `similarity_matrices.png` |
| Model sonuçları | `outputs/tables/deney1_results_d1.csv`, `deney2_*_d2.csv`, `outputs/figures/d1_*.png`, `d2_*.png` |
| Karşılaştırma tabloları ve grafikleri | `outputs/tables/ablation_ladder_d2_v2.csv`, `compare_*_cmp.csv`, `data_quality_d2.csv`, `extra_*_x.csv`, `scale_s300.csv` |
| Tüm sayılar tek dosyada | `reports/results.json` |

## Sonuçlar (100 bin oyun, 200 bin satır; oyuncu bazlı ayrım: 160.229 eğitim / 39.771 test)
| Deney | Test MAE (Elo) | RMSE | R² | CV MAE (5 kat, oyuncu gruplu) |
|---|---|---|---|---|
| Deney I (ham, yalnızca zorunlu düzenleme) | 214,5 | 268,4 | 0,347 | 218,6 ± 0,73 |
| Deney II önerilen (kodlama, eksiklik göstergeli doldurma, IQR kırpma, z-score, korelasyon filtresi) | 216,7 | 270,8 | 0,336 | 220,6 ± 0,58 |
| **Deney II nihai** (önerilen + açılış hedef kodlaması; CV ile seçildi) | **210,9** | **264,8** | **0,364** | **215,4 ± 0,70** |
| Deney II tam (ödevdeki tüm adımlar: + ayrıklaştırma, RF önemi seçimi, PCA) | 235,1 | 293,6 | 0,219 | 238,8 ± 1,71 |

**Ölçeklendirme (ayrı 300 bin oyunluk örnek, 480.031 eğitim satırı):** Deney I MAE 216,0 / R² 0,362, Deney II nihai MAE 212,9 / R² 0,378 (`outputs/tables/scale_s300.csv`). Test seti farklı olduğu için MAE yukarıdaki tabloyla doğrudan karşılaştırılmaz, R² karşılaştırılabilir: veri arttıkça iki deney de iyileşiyor, Deney II farkı korunuyor.

Kısaca: Random Forest ölçekleme ve aykırı değer işlemeden etkilenmiyor. Bilgi atan adımlar (ayrıklaştırma, özellik seçimi, PCA) performansı düşürüyor. IQR kırpması, IQR = 0 olan seyrek sütunları (ör. %79'u sıfır olan `time_pressure_share`) atlar. İyileşme, 453 kategorili ECO açılış kodunun eğitimden öğrenilen tipik rating'e çevrilmesinden (out-of-fold hedef kodlama) geliyor. Adım adım etki: `outputs/tables/ablation_ladder_d2_v2.csv`.

## Kurulum
```
pip install -r requirements.txt
```
Python 3.14; pandas, numpy, scikit-learn, scipy, matplotlib, seaborn, pyarrow, squarify, zstandard, pytest.

## Klasörler
- `DATA/samples/` küçük örnek (476 oyun). Betikler çalıştırılınca oluşan klasörler: `DATA/interim/` (örnek PGN, özellik tablosu), `DATA/processed/` (ön işlenmiş veri). Ham PGN `DATA/raw/` altına konur
- `src/` kod: `data` (PGN okuma, örnekleme, ayrım), `features` (hamle kalitesi, oyun özellikleri, açılış kodlama), `preprocessing` (doldurma, aykırı, ölçekleme, ayrıklaştırma, seçim, PCA), `models` (Pipeline ve deney çalıştırıcı), `analysis` (istatistik, benzerlik), `visualization`
- `scripts/` çalıştırma betikleri, `tests/` testler, `outputs/` tablolar ve grafikler, `reports/` rapor, sunum, results.json

## Çalıştırma sırası
```
python scripts/run_sampling.py   --pgn DATA/raw/lichess_2019-12.pgn --k 100000 --out DATA/interim/sample_100k.pgn   # ~35 dk
python scripts/build_table.py    --pgn DATA/interim/sample_100k.pgn --out DATA/interim/features_raw.parquet         # ~10 dk
python scripts/run_eda.py        --table DATA/interim/features_raw.parquet --tag raw
python scripts/run_deney1.py     --table DATA/interim/features_raw.parquet --tag d1
python scripts/run_deney2.py     --table DATA/interim/features_raw.parquet --tag d2     # adım adım merdiven + önerilen hat (~40 dk)
python scripts/run_deney2_final.py --table DATA/interim/features_raw.parquet --tag d2   # açılış kodlamalı aday, CV ile seçim, işlenmiş veri
python scripts/run_eda_processed.py                                                     # işlenmiş verinin yeniden analizi
python scripts/run_comparisons.py --table DATA/interim/features_raw.parquet
python scripts/run_extras.py     --table DATA/interim/features_raw.parquet --tag x
python scripts/run_similarity.py --table DATA/interim/features_raw.parquet --n 1000
python scripts/export_results.py                     # reports/results.json
python -m pytest tests -q
```
Ham PGN yoksa hızlı deneme için `DATA/samples/sample.pgn` (476 oyun) kullanılabilir (birkaç dakika).
Ölçeklendirme (isteğe bağlı): `run_sampling.py --k 300000 --out DATA/interim/sample_300k.pgn`, `build_table.py`, sonra `python scripts/run_scale.py --table DATA/interim/features_300k.parquet --tag s300`.

## Yöntem özeti
- **Hamle kalitesi:** motor değerlendirmesi -> kazanma olasılığı (Lichess formülü) -> olasılık kaybı -> sınıf (chess.com bantları: en iyi / mükemmel / iyi / hata / yanlış / blunder) ve Lichess hamle doğruluğu.
- **Sızıntı önlemi:** oyuncunun ve rakibin rating'i, RatingDiff özellik değil. Eğitim ve test oyuncuya göre ayrılır. Ölçekleme, doldurma, kırpma, seçim, PCA ve açılış kodlaması yalnızca eğitimden öğrenilir (sklearn Pipeline; açılış kodlaması oyuncu gruplu out-of-fold).
- **Seçim kuralı:** iki aday arasındaki son seçim eğitim içi 5 katlı CV MAE'sine göre yapıldı. Adaylar (adım adım merdiven, açılış ek deneyi) test sonuçları görülerek oluştu. Bu yüzden en güvenilir karşılaştırma CV MAE sütunudur.
- **Deney I minimum düzenleme:** kategorik kodlama (zorunlu) ve NaN -> 0 (zorunlu değil, scikit-learn 1.9 RF NaN kabul eder; en basit sabit doldurma olarak seçildi).
