# Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi

> Bu kopya, [AhmetSalihUmut/akilli_ofis_enerji_tahmini](https://github.com/AhmetSalihUmut/akilli_ofis_enerji_tahmini) projesinin şekil renkleri değiştirilmiş bir deneme sürümüdür.

Ertesi günün toplam cihaz elektrik tüketimini (`daily_energy_kwh`, kWh/gün) tahmin eden, sonuçları teknik ve operasyonel
açıdan açıklayan, uçtan uca yeniden üretilebilir bir veri bilimi projesi (AkademiQ ödevi).

> **Sınır:** Bu sistemde otomatik ekipman kontrolü yoktur. Çıktı, tesis yöneticisinin ertesi güne hazırlanmasını
> destekleyen analitik bir tahmin raporudur; nihai işletme veya mali karar vermez.

## Hızlı başlangıç

VS Code'da proje klasörünü açın (*File → Open Folder*), *Terminal → New Terminal* ile terminali açın ve şu komutu çalıştırın:

```bash
python run_all.py
```

macOS/Linux'ta `python` komutu yoksa `python3 run_all.py` yazın. Gereksinim: Python 3.10+ ve ilk kurulum için internet.

Komut sırasıyla:
1. `.venv` sanal ortamını oluşturur (yoksa) ve `requirements.txt` paketlerini kurar (değişmediyse atlar),
2. pipeline'ı çalıştırır: veri → kalite → günlük tablo → özellikler + sızıntı denetimi → kronolojik bölme →
   model arama/seçim → **tek seferlik** final test → görseller → `reports/final_report.md`,
3. `notebooks/01_eda_and_modeling.ipynb` dosyasını çalıştırıp çıktılarıyla kaydeder,
4. zorunlu doğrulamaları çalıştırır → `reports/validation_results.md`.

Toplam süre: ilk seferde paket kurulumu + yaklaşık 2–3 dakika; sonraki çalıştırmalarda yaklaşık 2 dakika.
VS Code'da `Ctrl+Shift+B` (varsayılan görev) aynı komutu çalıştırır. Notebook'u açtığınızda çekirdek olarak `.venv`
ortamını seçin.

Seçenekler: `--no-venv` (mevcut ortamı kullan), `--skip-install`, `--skip-notebook`.

Elle çalıştırma:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt        # birebir sürümler için: requirements-lock.txt
python -m src.pipeline                 # tüm analiz + rapor
python -m src.validate                 # zorunlu doğrulamalar
```

## Klasör yapısı

```text
akilli_ofis_enerji_tahmini/
├── run_all.py                         # tek komut: kurulum + pipeline + notebook + doğrulama
├── requirements.txt                   # uyumlu sürüm aralıkları
├── requirements-lock.txt              # raporu üreten birebir sürümler
├── data/
│   ├── raw/energydata_complete.csv    # UCI ham verisi (değiştirilmez, SHA-256 kontrollü)
│   └── processed/                     # daily_table.csv, feature_table.csv
├── src/
│   ├── config.py                      # yollar, veri sözleşmesi, eşikler, bölme oranları, arama ızgaraları
│   ├── data_loader.py                 # yükleme, kolon doğrulama, kalite raporu, günlük toplulaştırma (Wh→kWh)
│   ├── features.py                    # takvim, lag/rolling, önceki gün hava/iç ortam/aydınlatma, sızıntı denetimi
│   ├── train.py                       # kronolojik bölme, baseline'lar, Pipeline'lar, sınırlı arama, seçim
│   ├── evaluate.py                    # tek seferlik final test, hata analizi, vaka incelemeleri, yayın kapısı
│   ├── plots.py                       # 16 görsel (EDA + model hataları)
│   ├── report.py                      # reports/final_report.md üretimi
│   ├── validate.py                    # zorunlu doğrulamalar
│   ├── pipeline.py                    # uçtan uca akış
│   └── run_notebook.py                # notebook'u çalıştırıp kaydeder
├── notebooks/01_eda_and_modeling.ipynb
├── reports/
│   ├── final_report.md                # 14 bölümlük final rapor
│   ├── validation_results.md          # doğrulama sonuçları
│   ├── figures/                       # PNG görseller
│   └── tables/                        # tüm ara tablolar (CSV)
├── artifacts/                         # dondurulmuş modeller (joblib), seçim ve test kayıtları
└── docs/                              # ödev metni (PDF)
```

## Yöntem özeti

| Adım | Ne yapılıyor |
| --- | --- |
| Veri sözleşmesi | 29 gerçek kolon ad/sıra/tip kontrolü, SHA-256; veri setinde olmayan değişken eklenmez |
| Günlük hedef | `daily_energy_kwh = Σ Appliances (Wh / 10 dk) / 1000`; kapsama < %95 olan 2 kısmi gün dışlanır (0 ile doldurulmaz) |
| Özellikler | Takvim (haftanın günü, hafta sonu, Belçika tatili), `lag_1`, `lag_7`, 3/7 günlük ortalama/std/max, önceki günün hava ve iç ortam özetleri, HDD ve iç nem fazlası (fiziksel türetilmiş), önceki gün aydınlatma |
| Sızıntı kontrolü | Negatif kaydırma yok (AST taraması); bağımsız yeniden hesaplama; geleceği bozma (pertürbasyon) testi |
| Bölme | Kronolojik: eğitim 88 gün (2016-01-19 – 2016-04-15), doğrulama 21 gün (2016-04-16 – 2016-05-06), test 20 gün (2016-05-07 – 2016-05-26) |
| Ön işleme | `SimpleImputer` + `StandardScaler` + `OneHotEncoder`, `Pipeline` içinde, yalnızca eğitim satırlarında fit |
| Modeller | Naive lag_1, naive lag_7, MA7; Ridge, ElasticNet, RandomForest, HistGradientBoosting × 4 özellik seti; 134 ayarlık küçük arama |
| Seçim | Eğitim içi 4 expanding-window katı + doğrulama (61 gün) havuzlanmış MAE; %2 tolerans içinde en basit model |
| Final test | Seçim dondurulduktan sonra tek adımda; MAE, RMSE, WAPE, bias, baseline iyileşmesi, blok bootstrap güven aralığı |

## Çıktılar

- `reports/final_report.md` — 14 bölümlük rapor (lisans/atıf, veri sözlüğü, deney tablosu, tüm tarih aralıkları,
  paket sürümleri, operasyonel öneriler ve ≤ 1 sayfalık agent geçiş planı dahil). VS Code'da `Ctrl+Shift+V` ile önizleyin.
- `reports/validation_results.md` — zorunlu doğrulamaların sonuçları (≥ 90 gün, çakışmayan tarih aralıkları, sızıntı,
  ön işleme, test kullanımı, rapor yapısı vb.).
- `reports/figures/` — 16 görsel; `reports/tables/` — tüm ara tablolar.

## Veri kaynağı, lisans ve atıf

- **Veri seti:** UCI Machine Learning Repository, *Appliances Energy Prediction* —
  https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction — DOI: [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G)
- **Lisans:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Atıf:** Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5VC8G
- **Makale:** Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017). Data driven prediction models of energy use of
  appliances in a low-energy house. *Energy and Buildings*, 140, 81–97.
- **Kullanılan dosya:** `energydata_complete.csv` · **İndirme tarihi:** 18 Aralık 2026
- Veri dosyası projeyle birlikte gelir. Yeniden indirmek için UCI sayfasından `appliances+energy+prediction.zip`
  arşivini indirip içindeki `energydata_complete.csv` dosyasını `data/raw/` klasörüne koyun.

Not: Veri Belçika'daki düşük enerjili bir konuttan toplanmıştır; ödevdeki "akıllı ofis" senaryosu bu veriyle temsil
edilir. Gerçek bir ofiste kullanmadan önce o binanın verisiyle yeniden eğitim gerekir.

## Sorun giderme

- **`python` bulunamadı:** `python3 run_all.py` (macOS/Linux) veya `py run_all.py` (Windows) deneyin.
- **Sanal ortam oluşturulamadı (Ubuntu/Debian):** `sudo apt install python3-venv` ya da `python run_all.py --no-venv`.
- **Paket kurulamadı:** İnternet bağlantısını kontrol edin; birebir test edilen sürümler için
  `pip install -r requirements-lock.txt`.
- **Notebook çekirdeği:** VS Code'da sağ üstten *Select Kernel → Python Environments → .venv* seçin.

**VS Code'da açtıktan sonra yapacağınız tek komut:** `python run_all.py`
