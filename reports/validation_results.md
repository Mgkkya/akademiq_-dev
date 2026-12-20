# Doğrulama sonuçları

Çalıştırma: `python -m src.validate` · 2026-12-18 13:14 UTC

## Zorunlu sorular

1. **Günlük kayıt sayısı >= 90 ve tarih aralıklarının çakışmadığı doğrulandı mı?** **Evet.** 136 geçerli gün (2016-01-12 – 2016-05-26); takvim günü 138, dışlanan 2. eğitim 2016-01-19 – 2016-04-15 (88 gün, %68,2) < doğrulama 2016-04-16 – 2016-05-06 (21 gün, %16,3) < test 2016-05-07 – 2016-05-26 (20 gün, %15,5); kesişim yok.
2. **`reports/final_report.md` içinde 1-14 başlık sırası, lisans/atıf/indirme tarihi (18 Aralık 2026, `energydata_complete.csv`), "otomatik ekipman kontrolü yoktur" sınırı ve 1 sayfayı geçmeyen agent geçiş planı var mı?** **Evet.** 14 ana başlık bulundu: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]. Tümü bölüm 3'te mevcut. İfade 3 kez geçiyor (bölüm 13'te var). 368 kelime (sınır 450), tahmini 34 satır (sınır 46; A4/11 pt ≈ 1 sayfa), kapsanan konu 8/8, raporun son bölümü: evet.

## Tüm kontroller

| ID | Kontrol | Durum | Ayrıntı |
| --- | --- | --- | --- |
| V01 | Zorunlu dosya yapısı mevcut | GEÇTİ | Tüm zorunlu dosyalar mevcut |
| V02 | Gerçek kolonlar doğrulandı; sahte kolon yok | GEÇTİ | 29 kolon sözleşmeyle birebir; kullanılan 25 kaynak kolonun tamamı dosyada; SHA-256 eşleşti |
| V03 | Günlük tabloda >= 90 geçerli kayıt | GEÇTİ | 136 geçerli gün (2016-01-12 – 2016-05-26); takvim günü 138, dışlanan 2 |
| V04 | Modelleme tablosunda >= 90 satır | GEÇTİ | 129 satır (2016-01-19 – 2016-05-26) |
| V05 | Wh -> kWh dönüşümü (daily_energy_kwh = ΣAppliances / 1000) | GEÇTİ | 136 günün tamamında kWh x 1000 = ham Wh toplamı; toplam 1.907,41 kWh |
| V06 | Eksik kapsamalı günler 0 ile doldurulmadı | GEÇTİ | 2 kısmi günün hedefi NaN (dışlandı); hedefte 0 değeri sayısı 0 |
| V07 | Tarih aralıkları kronolojik ve çakışmıyor | GEÇTİ | eğitim 2016-01-19 – 2016-04-15 (88 gün, %68,2) < doğrulama 2016-04-16 – 2016-05-06 (21 gün, %16,3) < test 2016-05-07 – 2016-05-26 (20 gün, %15,5); kesişim yok |
| V08 | Gecikmeli özelliklerde hedef sızıntısı yok | GEÇTİ | 31/31 üretim özelliği yeniden hesaplama ve 12 kesimli pertürbasyon testinden geçti; 9 shift çağrısının tamamı pozitif; senaryo (hedef gün) özellikleri 12/12 kesimde değişti (tahmin anında mevcut olmadıkları doğrulandı) |
| V09 | Ön işleme yalnızca eğitim döneminde (Pipeline içinde) fit edildi | GEÇTİ | 16 kayıtlı pipeline: imputer medyanları ve scaler ortalamaları eğitim istatistikleriyle eşleşiyor (maks. fark 0.0e+00); eğitim+doğrulama ortalamalarından farkı ≥ 0,181 (yani doğrulama/test verisi fit'e girmedi) |
| V10 | Final test yalnızca model seçimi bittikten sonra tek adımda kullanıldı | GEÇTİ | seçim 2026-12-18 13:13:53 UTC < test 2026-12-18 13:13:53 UTC; test kaydındaki seçim özeti güncel seçimle aynı; seçimde kullanılan son tarih 2016-05-06 < test başlangıcı 2016-05-07 |
| V11 | Hiperparametre araması yalnızca eğitim/doğrulama dönemiyle sınırlı | GEÇTİ | 134 ayar, her biri aynı 61 örneklem-dışı geliştirme gününde değerlendirildi; son değerlendirme günü 2016-05-06 ≤ doğrulama sonu 2016-05-06 |
| V12 | Naive baseline, düzenlenmiş doğrusal model ve ağaç tabanlı model karşılaştırıldı | GEÇTİ | Aileler: elasticnet, hist_gradient_boosting, ma7, naive_lag1, naive_lag7, random_forest, ridge |
| V13 | MAE, RMSE, WAPE, bias, baseline iyileşmesi, en kötü 5 hata, yüksek/düşük gün özeti | GEÇTİ | test_metrikleri.csv, test_en_buyuk_5_hata.csv, test_grup_hatalari.csv mevcut ve eksiksiz |
| V14 | En az 6 EDA görseli + actual-vs-predicted, zaman içinde hata, hata dağılımı | GEÇTİ | 9 EDA görseli, 3/3 zorunlu model görseli; toplam 16 görsel |
| V15 | Yayın kapısı: eksik kapsama ve imkânsız değerde tahmin yayınlanmıyor | GEÇTİ | temiz veri -> YAYINLA; önceki günden 40 ölçüm silinince -> YAYINLAMA; negatif sayaç değeri -> YAYINLAMA |
| V16 | Tatil göstergesi veri kaynağıyla uyumlu (Belçika 2016) | GEÇTİ | Aralıktaki tatiller: 2016-03-27, 2016-03-28, 2016-05-01, 2016-05-05, 2016-05-15, 2016-05-16 |
| V17 | Rapor 1-14 başlık sırasını izliyor | GEÇTİ | 14 ana başlık bulundu: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] |
| V18 | Lisans, atıf, DOI, kaynak adresi, indirme tarihi (18 Aralık 2026) ve dosya adı raporda | GEÇTİ | Tümü bölüm 3'te mevcut |
| V19 | "Otomatik ekipman kontrolü yoktur" sınırı raporda | GEÇTİ | İfade 3 kez geçiyor (bölüm 13'te var) |
| V20 | Agent geçiş planı (1 sayfayı geçmeyen) raporun sonunda | GEÇTİ | 368 kelime (sınır 450), tahmini 34 satır (sınır 46; A4/11 pt ≈ 1 sayfa), kapsanan konu 8/8, raporun son bölümü: evet |
| V21 | Her görselin altında bulgu ve operasyonel yorum var | GEÇTİ | 'Bulgu' ve 'Operasyonel anlam' içeren görsel 16/16 |
| V22 | Raporda tüm tarih aralıkları, veri sözlüğü, deney tablosu, sürümler, talimat, nedensellik uyarısı | GEÇTİ | Tümü mevcut |
| V23 | Notebook çalıştırılmış ve çıktılı | GEÇTİ | 10/10 kod hücresi çalıştırılmış; hata çıktısı 0 |

**Özet:** 23 kontrol, 0 KALDI, 0 UYARI.
