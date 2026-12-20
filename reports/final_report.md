# Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi — Final Raporu

> Bu rapor kod tarafından üretilir (`python run_all.py` veya `python -m src.pipeline`); içindeki tüm sayılar aynı çalıştırmanın çıktılarıdır. Üretim zamanı: 2026-12-18 13:13 UTC. Hata işareti her yerde **hata = tahmin − gerçek** olarak tanımlıdır (pozitif = fazla tahmin, negatif = eksik tahmin). Sayılar Türkçe biçimdedir (ondalık virgül).

## 1. Yönetici özeti

- **Amaç:** Bir sonraki günün toplam cihaz elektrik tüketimini (`daily_energy_kwh`, kWh/gün) bir gün önceden tahmin ederek enerji bütçesi, klima/aydınlatma planı ve yoğun gün hazırlığını desteklemek. **Sınır:** bu sistemde otomatik ekipman kontrolü yoktur; çıktı, tesis yöneticisinin okuduğu analitik bir tahmin raporudur ve nihai işletme ya da mali karar vermez.
- **Veri:** UCI *Appliances Energy Prediction* (DOI 10.24432/C5VC8G, CC BY 4.0), `energydata_complete.csv`, indirme tarihi 18 Aralık 2026. 19.735 adet 10 dakikalık kayıt (2016-01-11 – 2016-05-27) → **136 geçerli gün** (2016-01-12 – 2016-05-26). Veri Belçika'daki düşük enerjili bir konuttan gelir; "akıllı ofis" ödevin senaryosudur (§2).
- **Yöntem:** Wh → kWh günlük toplulaştırma; tahmin anında bilinen 31 üretim özelliği (takvim ve geçmiş; sızıntı denetiminden 31/31 geçti); kronolojik bölme (eğitim 88 / doğrulama 21 / test 20 gün); 3 baseline ve 4 model ailesi × 4 özellik seti, toplam 134 ayarlık sınırlı arama. Tüm seçimler, eğitim+doğrulama dönemindeki 61 örneklem-dışı günle yapıldı; test seti en sonda bir kez kullanıldı.
- **Seçilen model:** Ridge · F1: geçmiş tüketim (alpha=30). Hava, iç ortam ve aydınlatma özellikleri geliştirme döneminde hatayı **artırdı**; en iyi sonuç yalnızca geçmiş tüketimle alındı.
- **Final test (20 gün, 2016-05-07 – 2016-05-26):** MAE **3,41 kWh**, RMSE 4,29 kWh, WAPE %24,9, ortalama hata +0,67 kWh (fazla tahmin yapılan günlerin payı %65). Naive baseline'a (geçen haftanın aynı günü, lag_7) göre MAE'de %9,4, RMSE'de %24,2 iyileşme; ancak 20 günlük testte bu fark istatistiksel olarak belirsiz (blok bootstrap %95 GA: -1,66 … +1,07 kWh). Basit "son 7 gün ortalaması" kuralı (MA7) testte MAE'de biraz daha iyi (3,31 kWh), RMSE'de daha kötü (4,71 kWh).
- **Kritik sınırlılık:** Yüksek tüketimli günler (≥ 16,4 kWh, eğitim 75. yüzdeliği) sistematik olarak eksik tahmin ediliyor (test: 3/3 gün, ortalama -8,3 kWh). Model test döneminde hiçbir günü yüksek olarak öngörmedi. Bu günler gün boyu tekrarlanan 2–5 kW'lık yük bloklarıyla oluşuyor ve önceki günlerin verisinde izleri yok.
- **Öneri:** Tahmin haftalık/aylık enerji bütçesi ve tipik gün planı için kullanılabilir (20 günlük toplamda hata +%4,9); yoğun gün hazırlığı için tek başına kullanılmamalı. %80 tahmin aralığının testteki kapsama oranı %60 oldu; aralık yeni verilerle yeniden kalibre edilmeli (§13).

## 2. İş problemi, kullanıcı ve karar bağlamı

Bir binanın enerji operasyon ekibi ertesi günün elektrik tüketimini önceden bilmek ister: enerji bütçesini izlemek, klima ve aydınlatma planını hazırlamak, yoğun günlere önceden hazırlanmak ve tasarruf fırsatlarını görmek için. Bu çalışma, geçmiş ölçümlerden günlük toplam tüketimi tahmin eden ve sonucun ne kadar güvenilir olduğunu açıklayan bir analiz çözümüdür.

| Öğe | Tanım |
| --- | --- |
| Kullanıcı | Tesis yöneticisi ve enerji operasyon ekibi |
| Tahmin hedefi | D+1 günü toplam cihaz tüketimi, `daily_energy_kwh` (kWh/gün) |
| Tahmin anı | D günü 23:50 ölçümü alındıktan sonra (D+1 başlamadan önce) |
| Desteklenen kararlar | Enerji bütçesi takibi, klima/aydınlatma planı, yoğun gün hazırlığı, tasarruf incelemesi |
| Çıktı | Nokta tahmin + %80 tahmin aralığı + yayın durumu (YAYINLA / İNSAN İNCELEMESİ / YAYINLAMA) + yüksek tüketim işareti |
| Karar yetkisi | İnsanda. Otomatik ekipman kontrolü yoktur; otomatik mali karar önerisi üretilmez. |

**Veri ve senaryo uyumu.** Veri seti bir ofis binasından değil, Belçika'da düşük enerjili bir konuttan toplanmıştır (oda adları: mutfak, oturma odası, çamaşır odası, ofis odası, banyo, ütü odası, genç odası, ebeveyn odası). Ödevdeki akıllı ofis senaryosu bu veriyle temsil edildi. Veri setinde bulunmayan çalışan sayısı, doluluk, gelir veya cihaz çalışma süresi gibi değişkenler **eklenmedi**. Konut davranışı (ör. hafta sonu evde bulunma) bir ofisinkinden farklıdır; bu nedenle model gerçek bir ofiste kullanılmadan önce o binanın verisiyle yeniden eğitilmelidir.

## 3. Veri kaynağı, lisans, zaman aralığı ve veri sözleşmesi

### 3.1 Kaynak, lisans ve atıf

| Alan | Değer |
| --- | --- |
| Veri seti | Appliances Energy Prediction (UCI veri seti no. 374) |
| Depo | UCI Machine Learning Repository |
| Kaynak adresi | https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction |
| DOI | 10.24432/C5VC8G (https://doi.org/10.24432/C5VC8G) |
| Lisans | Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/legalcode. Uygun atıf yapılması koşuluyla paylaşma ve uyarlama serbesttir. |
| Atıf (veri seti) | Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G |
| Atıf (makale) | Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017). Data driven prediction models of energy use of appliances in a low-energy house. Energy and Buildings, 140, 81-97. https://doi.org/10.1016/j.enbuild.2017.01.083 |
| Kullanılan dosya | `energydata_complete.csv` (UCI arşivi: `appliances+energy+prediction.zip`) |
| İndirme tarihi | 18 Aralık 2026 (2026-12-18) |
| Dosya boyutu / SHA-256 | 11.979.363 bayt / `2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d` |
| Projedeki konum | `data/raw/energydata_complete.csv` |
| Hava verisi | Chièvres Havalimanı meteoroloji istasyonu (Belçika), rp5.ru; UCI açıklamasına göre saatlik veri 10 dakikaya enterpolasyonla birleştirilmiştir |
| Ek kaynak | https://github.com/LuisM78/Appliances-energy-prediction-data |

### 3.2 İndirme ve klasör yapısı

Veri dosyası projeyle birlikte teslim edilir (`data/raw/energydata_complete.csv`). Yeniden indirmek için: (1) https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction sayfasında *Download* ile `appliances+energy+prediction.zip` arşivini indirin; (2) arşivden `energydata_complete.csv` dosyasını çıkarın; (3) `data/raw/` klasörüne koyun. Pipeline dosyanın SHA-256 özetini kontrol eder; farklı bir sürümde durur.

```text
akilli_ofis_enerji_tahmini/
├── data/raw/energydata_complete.csv      # ham veri (değiştirilmez)
├── data/processed/                       # daily_table.csv, feature_table.csv
├── src/                                  # config, data_loader, features, train, evaluate, plots, report, validate, pipeline
├── notebooks/01_eda_and_modeling.ipynb   # adım adım EDA ve modelleme
├── reports/final_report.md               # bu rapor
├── reports/figures/  reports/tables/       # görseller ve tablolar
├── artifacts/                            # dondurulmuş modeller, seçim ve test kayıtları
└── run_all.py                            # tek komutla kurulum + çalıştırma
```

### 3.3 Tüm zaman aralıkları

| Kapsam | Başlangıç | Bitiş | Büyüklük |
| --- | --- | --- | --- |
| Ham veri (10 dk kayıt) | 2016-01-11 17:00 | 2016-05-27 18:00 | 19.735 kayıt |
| Takvim günleri | 2016-01-11 | 2016-05-27 | 138 gün |
| Geçerli günlük tablo | 2016-01-12 | 2016-05-26 | 136 gün |
| Isınma (gecikme penceresi) | 2016-01-12 | 2016-01-18 | 7 gün |
| Modelleme tablosu | 2016-01-19 | 2016-05-26 | 129 gün |
| Eğitim | 2016-01-19 | 2016-04-15 | 88 gün (%68,2) |
| Doğrulama | 2016-04-16 | 2016-05-06 | 21 gün (%16,3) |
| Final test | 2016-05-07 | 2016-05-26 | 20 gün (%15,5) |
| Geliştirme değerlendirme günleri (iç katlar + doğrulama) | 2016-03-07 | 2016-05-06 | 61 gün |

### 3.4 Veri sözleşmesi

| Kural | Beklenen | İhlal durumunda |
| --- | --- | --- |
| Dosya kimliği | SHA-256 beklenen özetle aynı | Pipeline durur (`DataContractError`) |
| Kolonlar | 29 kolon; ad ve sıra birebir (`config.EXPECTED_COLUMNS`) | Pipeline durur; eksik/sahte kolon üretilmez |
| Tipler | `date` dışındaki tüm kolonlar sayısal | Pipeline durur |
| Zaman damgası | `%Y-%m-%d %H:%M:%S`, artan sıralı, 10 dakika adım | Düzensizlik kalite raporunda sayılır |
| Birimler | Appliances ve lights: Wh / 10 dk; sıcaklık: °C; nem: %; basınç: mm Hg; rüzgâr: m/s; görüş: km | - |
| Geçerli gün | Kapsama ≥ %95 (≥ 137 / 144 ölçüm) | Gün hedefi NaN (0 değil) ve modelleme dışı; ertesi gün tahmini yayınlanmaz |
| Fiziksel sınır | 0 ≤ Appliances ≤ 1.500 Wh / 10 dk | İlgili gün için tahmin yayınlanmaz |
| Kullanılmayan kolonlar | rv1, rv2, T6, RH_6 | Gerekçeli dışlama (§3.5, §4.6) |
| Veri setinde olmayanlar | Doluluk, çalışan sayısı, gelir, cihaz çalışma süresi | Eklenmez; türetilmez |

### 3.5 Veri sözlüğü

| Kolon | Açıklama | Birim | Ölçüm kaynağı | Bu projede kullanım |
| --- | --- | --- | --- | --- |
| `date` | Zaman damgası (yıl-ay-gün saat:dakika:saniye), 10 dakikalık kayıt | - | Kayıt sistemi | Günlük toplulaştırma ve takvim özellikleri |
| `Appliances` | Cihazların 10 dakikalık kayıt aralığındaki enerji tüketimi (hedefin kaynağı) | Wh / 10 dk | m-bus enerji sayacı | Hedef (daily_energy_kwh) ve geçmiş tüketim özellikleri |
| `lights` | Aydınlatma armatürlerinin 10 dakikalık enerji tüketimi | Wh / 10 dk | m-bus enerji sayacı | prev_lights_kwh (F4) |
| `T1` | Mutfak sıcaklığı | °C | ZigBee sensör ağı | İç ortam sıcaklık ortalaması, moisture excess (F3) |
| `RH_1` | Mutfak bağıl nemi | % | ZigBee sensör ağı | İç ortam nem ortalaması, moisture excess (F3) |
| `T2` | Oturma odası sıcaklığı | °C | ZigBee sensör ağı | İç ortam sıcaklık ortalaması, moisture excess (F3) |
| `RH_2` | Oturma odası bağıl nemi | % | ZigBee sensör ağı | İç ortam nem ortalaması, moisture excess (F3) |
| `T3` | Çamaşır odası sıcaklığı | °C | ZigBee sensör ağı | İç ortam sıcaklık ortalaması, moisture excess (F3) |
| `RH_3` | Çamaşır odası bağıl nemi | % | ZigBee sensör ağı | İç ortam nem ortalaması, moisture excess (F3) |
| `T4` | Ofis odası sıcaklığı | °C | ZigBee sensör ağı | İç ortam sıcaklık ortalaması, moisture excess (F3) |
| `RH_4` | Ofis odası bağıl nemi | % | ZigBee sensör ağı | İç ortam nem ortalaması, moisture excess (F3) |
| `T5` | Banyo sıcaklığı | °C | ZigBee sensör ağı | İç ortam sıcaklık ortalaması, moisture excess (F3) |
| `RH_5` | Banyo bağıl nemi | % | ZigBee sensör ağı | İç ortam nem ortalaması, moisture excess (F3) |
| `T6` | Bina dışı sıcaklık (kuzey cephe) | °C | ZigBee sensör ağı | Kullanılmadı: Bina dışı kuzey cephe sensörü; istasyon sıcaklığı (T_out) ile r≈0,98 ve güneşlenmeden etkilenebilir; dış sıcaklık için T_out kullanıldı. |
| `RH_6` | Bina dışı bağıl nem (kuzey cephe) | % | ZigBee sensör ağı | Kullanılmadı: Fiziksel olarak şüpheli düşük değerler (%1 tabanı) içeriyor; dış nem için istasyonun RH_out değeri kullanıldı. |
| `T7` | Ütü odası sıcaklığı | °C | ZigBee sensör ağı | İç ortam sıcaklık ortalaması, moisture excess (F3) |
| `RH_7` | Ütü odası bağıl nemi | % | ZigBee sensör ağı | İç ortam nem ortalaması, moisture excess (F3) |
| `T8` | Genç odası 2 sıcaklığı | °C | ZigBee sensör ağı | İç ortam sıcaklık ortalaması, moisture excess (F3) |
| `RH_8` | Genç odası 2 bağıl nemi | % | ZigBee sensör ağı | İç ortam nem ortalaması, moisture excess (F3) |
| `T9` | Ebeveyn odası sıcaklığı | °C | ZigBee sensör ağı | İç ortam sıcaklık ortalaması, moisture excess (F3) |
| `RH_9` | Ebeveyn odası bağıl nemi | % | ZigBee sensör ağı | İç ortam nem ortalaması, moisture excess (F3) |
| `T_out` | Dış hava sıcaklığı | °C | Chièvres istasyonu (saatlik veri, enterpolasyonlu) | prev_t_out_*, prev_hdd, prev_t_in_out_diff (F3); senaryo |
| `Press_mm_hg` | Atmosfer basıncı | mm Hg | Chièvres istasyonu (saatlik veri, enterpolasyonlu) | prev_* günlük ortalama (F3); senaryo |
| `RH_out` | Dış bağıl nem | % | Chièvres istasyonu (saatlik veri, enterpolasyonlu) | prev_* günlük ortalama (F3); senaryo |
| `Windspeed` | Rüzgâr hızı | m/s | Chièvres istasyonu (saatlik veri, enterpolasyonlu) | prev_* günlük ortalama (F3); senaryo |
| `Visibility` | Görüş mesafesi | km | Chièvres istasyonu (saatlik veri, enterpolasyonlu) | prev_* günlük ortalama (F3); senaryo |
| `Tdewpoint` | Çiy noktası sıcaklığı | °C | Chièvres istasyonu (saatlik veri, enterpolasyonlu) | prev_* günlük ortalama (F3); senaryo |
| `rv1` | Rastgele değişken 1 (veri setine model testi için eklenmiş) | boyutsuz | Yapay | Kullanılmadı: Veri sahibinin eklediği rastgele değişken; tahmin gücü tasarım gereği yoktur. |
| `rv2` | Rastgele değişken 2 (veri setine model testi için eklenmiş) | boyutsuz | Yapay | Kullanılmadı: rv1 ile birebir aynı (tüm satırlarda eşit); rastgele değişken. |

Türetilmiş günlük tablonun (`data/processed/daily_table.csv`) ve özellik tablosunun (`data/processed/feature_table.csv`) kolonları §5.4 ve §7.2'de açıklanmıştır.

## 4. Veri kalite raporu

### 4.1 Veri boyutu, kolon adları ve veri tipleri

Dosya 19.735 satır × 29 kolondur ve kolon adları sözleşmeyle birebir aynıdır. `date` metin olarak okunup tarih-saate çevrildi; `Appliances` ve `lights` tamsayı (int64), diğer 26 kolon ondalıklı (float64) tiptedir.

| Kolon | Veri tipi | Birim | Eksik | Min | Medyan | Max |
| --- | --- | --- | --- | --- | --- | --- |
| date | datetime64[us] | - | 0 | – | – | – |
| Appliances | int64 | Wh / 10 dk | 0 | 10,00 | 60,00 | 1.080,00 |
| lights | int64 | Wh / 10 dk | 0 | 0,00 | 0,00 | 70,00 |
| T1 | float64 | °C | 0 | 16,79 | 21,60 | 26,26 |
| RH_1 | float64 | % | 0 | 27,02 | 39,66 | 63,36 |
| T2 | float64 | °C | 0 | 16,10 | 20,00 | 29,86 |
| RH_2 | float64 | % | 0 | 20,46 | 40,50 | 56,03 |
| T3 | float64 | °C | 0 | 17,20 | 22,10 | 29,24 |
| RH_3 | float64 | % | 0 | 28,77 | 38,53 | 50,16 |
| T4 | float64 | °C | 0 | 15,10 | 20,67 | 26,20 |
| RH_4 | float64 | % | 0 | 27,66 | 38,40 | 51,09 |
| T5 | float64 | °C | 0 | 15,33 | 19,39 | 25,80 |
| RH_5 | float64 | % | 0 | 29,82 | 49,09 | 96,32 |
| T6 | float64 | °C | 0 | -6,07 | 7,30 | 28,29 |
| RH_6 | float64 | % | 0 | 1,00 | 55,29 | 99,90 |
| T7 | float64 | °C | 0 | 15,39 | 20,03 | 26,00 |
| RH_7 | float64 | % | 0 | 23,20 | 34,86 | 51,40 |
| T8 | float64 | °C | 0 | 16,31 | 22,10 | 27,23 |
| RH_8 | float64 | % | 0 | 29,60 | 42,38 | 58,78 |
| T9 | float64 | °C | 0 | 14,89 | 19,39 | 24,50 |
| RH_9 | float64 | % | 0 | 29,17 | 40,90 | 53,33 |
| T_out | float64 | °C | 0 | -5,00 | 6,92 | 26,10 |
| Press_mm_hg | float64 | mm Hg | 0 | 729,30 | 756,10 | 772,30 |
| RH_out | float64 | % | 0 | 24,00 | 83,67 | 100,00 |
| Windspeed | float64 | m/s | 0 | 0,00 | 3,67 | 14,00 |
| Visibility | float64 | km | 0 | 1,00 | 40,00 | 66,00 |
| Tdewpoint | float64 | °C | 0 | -6,60 | 3,43 | 15,50 |
| rv1 | float64 | boyutsuz | 0 | 0,01 | 24,90 | 50,00 |
| rv2 | float64 | boyutsuz | 0 | 0,01 | 24,90 | 50,00 |

### 4.2 En erken / en geç tarih ve yinelenen zaman damgaları

- En erken kayıt **2016-01-11 17:00:00**, en geç kayıt **2016-05-27 18:00:00**.
- Yinelenen zaman damgası: **0**; tamamen yinelenen satır: **0**.
- Ardışık zaman farkı 10 dakikadan farklı olan aralık sayısı: **0**. Kayıt aralığında beklenen 19.735 zaman damgasının tamamı mevcut (eksik zaman damgası: **0**).
- Yaz saati: Belçika'da 27 Mart 2016'da saatler ileri alınmasına rağmen o gün 144 kayıt vardır (yerel saatte 138 beklenirdi). Kayıtlar, yaz saati uygulanmayan sabit bir saat diliminde tutulmuş görünüyor. Günlük toplamlar bundan etkilenmez; saat bazlı yorumlarda ±1 saat belirsizlik vardır.

### 4.3 Eksik değerlerin alan ve zaman bazında dağılımı

Tüm kolonlarda eksik değer sayısı **0**'dır (§4.1 tablosundaki *Eksik* sütunu). Zaman bazında da eksik hücre yoktur: eksik hücre içeren gün sayısı **0**, ay bazında (Ocak–Mayıs) eksik hücre sayısı her ay 0. Tek eksiklik türü, kaydın başladığı ve bittiği günlerin kısmi olmasıdır (§4.4).

### 4.4 Günlük ölçüm sayısı ve ölçüm kapsama oranı

![Şekil 1. Günlük ölçüm kapsaması](figures/01_olcum_kapsamasi.png)

*Şekil 1. Günlük ölçüm kapsaması*  
**Bulgu:** 138 takvim gününden 136 tanesinde 144/144 ölçüm var (%100 kapsama). Yalnızca kaydın başladığı 2016-01-11 (42/144, %29,2; 17:00-23:50) ve bittiği 2016-05-27 (109/144, %75,7; 00:00-18:00) kısmi. Aradaki günlerde hiç eksik ölçüm yok.  
**Operasyonel anlam:** Kısmi günlerin toplamı gerçek günlük tüketimi temsil etmez; bu günler 0 ile doldurulmadan dışlandı. Canlı sistemde aynı kural geçerli: önceki günün kapsaması %95'in altındaysa ertesi gün tahmini yayınlanmaz.

### 4.5 Enerji tüketiminin fiziksel olarak şüpheli değerleri

| Kontrol | Kayıt sayısı | Karar / yorum |
| --- | --- | --- |
| Appliances < 0 Wh (fiziksel olarak imkânsız) | 0 | Yok; kontrol geçti |
| Appliances = 0 Wh (baz yük varken beklenmez) | 0 | Yok; en düşük değer 10 Wh |
| Appliances > 1500 Wh/10 dk (> 9 kW ortalama güç) | 0 | Yok; konut bağlantısı için olağandışı değer bulunmadı |
| Appliances >= 500 Wh/10 dk (>= 3 kW; yüksek ama mümkün) | 301 | Korundu: fırın/çamaşır gibi yüklerle uyumlu kısa pikler |
| Appliances > Q3 + 3·IQR (250 Wh) istatistiksel aykırı | 1.531 | Korundu: sağa çarpık tüketim dağılımının doğal kuyruğu |
| Appliances 10 Wh'nin katı değil (sayaç çözünürlüğü) | 0 | Tüm değerler 10 Wh adımlı: ölçüm çözünürlüğü 10 Wh |
| lights < 0 Wh | 0 | Yok |
| lights 10 Wh'nin katı değil | 0 | Tüm değerler 10 Wh adımlı |
| lights = 0 Wh olan kayıt payı (%) | 77,3 | Aydınlatmanın çoğu zaman kapalı olduğu dönemler; hata değil |

`Appliances` en düşük 10 Wh, en yüksek 1.080 Wh / 10 dk (≈ 6,48 kW ortalama güç). Negatif, sıfır veya konut bağlantısı için olağandışı (> 9 kW) değer yoktur. Yüksek ama mümkün pikler gerçek tüketim olarak korundu; silinmeleri tam da yönetilmesi gereken yoğun günleri yok ederdi.

### 4.6 İç/dış sıcaklık ve nem aralıkları

| Değişken grubu | Kolonlar | Min | Max | Makul aralık | Aralık dışı | Not |
| --- | --- | --- | --- | --- | --- | --- |
| İç ortam sıcaklıkları (°C) | T1, T2, T3, T4, T5, T7, T8, T9 | 14,89 | 29,86 | [5, 40] | 0 | – |
| İç ortam bağıl nem (%) | RH_1, RH_2, RH_3, RH_4, RH_5, RH_7, RH_8, RH_9 | 20,46 | 96,32 | [0, 100] | 0 | Banyo (RH_5) duş kaynaklı yüksek nem pikleri içerir |
| Dış sıcaklık - istasyon (°C) | T_out | -5,00 | 26,10 | [-30, 45] | 0 | – |
| Dış sıcaklık - bina kuzey cephe (°C) | T6 | -6,07 | 28,29 | [-30, 45] | 0 | – |
| Dış bağıl nem - istasyon (%) | RH_out | 24,00 | 100,00 | [0, 100] | 0 | – |
| Dış bağıl nem - bina kuzey cephe (%) | RH_6 | 1,00 | 99,90 | [5, 100] | 1.949 | 1.949 kayıt < %5 (şüpheli; istasyon RH_out min %24) |
| Basınç (mm Hg) | Press_mm_hg | 729,30 | 772,30 | [675, 825] | 0 | – |
| Rüzgâr hızı (m/s) | Windspeed | 0,00 | 14,00 | [0, 60] | 0 | – |
| Görüş (km) | Visibility | 1,00 | 66,00 | [0, 100] | 0 | – |

![Şekil 2. Sıcaklık ve nem aralıkları (10 dakikalık ham ölçümler)](figures/08_sicaklik_nem_araliklari.png)

*Şekil 2. Sıcaklık ve nem aralıkları (10 dakikalık ham ölçümler)*  
**Bulgu:** İç ortam sıcaklıkları 14,9–29,9 °C, iç nem %20,5–%96,3 (üst uç banyo, RH_5: duş kaynaklı pikler); hepsi fiziksel aralıkta. İstasyonun dış sıcaklığı -5,0–26,1 °C. Kuzey cephedeki dış nem sensöründe (RH_6) 1.949 kayıt %5'in altında (1.452 kayıt tam %1; 41 gün, 2016-04-07 – 2016-05-27). Aynı dönemde istasyonun dış nemi en düşük %24 oluyor; bu da sensörün alt sınıra takıldığını ya da arızalandığını düşündürüyor.  
**Operasyonel anlam:** RH_6 ve onunla eşleşen T6 modelde kullanılmadı; dış koşullar için meteoroloji istasyonu verisi tercih edildi. Canlı sistemde bir sensörün fiziksel olarak imkânsız bir değere takılması anomali olarak işaretlenmeli ve o sensörü kullanan tahminler incelemeye alınmalı.

Diğer kontroller: çiy noktasının hava sıcaklığını aştığı kayıt sayısı **0** (fiziksel tutarlılık geçti). `rv1` ve `rv2` tüm satırlarda birebir aynıdır; veri sahibinin eklediği rastgele değişkenler olduklarından modele alınmadı. İstasyon değişkenlerinde saat içi ikinci farkların sıfır olan payı %100, kırılmalar ise saat başlarında: dış hava verisi saatlik gözlemlerin doğrusal enterpolasyonudur (UCI açıklamasıyla tutarlı). Bu nedenle 10 dakikalık hava değişkenliği gerçek değişkenliği temsil etmez; günlük özetler (ortalama, min, max) bu sınırla yorumlanmalıdır. Günlük hedefin dağılımı, çeyrekleri ve aykırı günleri §6.2'de, hafta içi/hafta sonu karşılaştırması §6.3'te verilmiştir.

## 5. Günlük toplulaştırma ve birim dönüşümü

### 5.1 Hedefin tanımı ve birimi

`Appliances`, her 10 dakikalık kayıt aralığında harcanan enerjidir (Wh). Günlük hedef, takvim günündeki 144 kaydın toplamıdır:

```text
daily_energy_wh(d)  = Σ Appliances_i   (i ∈ gün d; 144 kayıt)       [Wh/gün]
daily_energy_kwh(d) = daily_energy_wh(d) / 1000                    [kWh/gün]
ortalama güç (kW)   = daily_energy_kwh(d) / 24 saat
```

### 5.2 Örnek hesap ve doğrulama

- 12 Ocak 2016 (Salı): 144 ölçüm, ΣAppliances = 12.340 Wh → 12.340 / 1000 = **12,34 kWh** → ortalama güç 0,514 kW.
- En yüksek gün 4 Nisan 2016: ΣAppliances = 27.150 Wh → **27,15 kWh** (ortalama 1,13 kW).
- Doğrulama: 136 geçerli günün tamamında `daily_energy_kwh × 1000` ham Wh toplamına eşittir; dönem toplamı 1.907,41 kWh (GEÇTİ).

### 5.3 Eksik kapsamalı günler: karar ve etkisi

Kural: kapsama oranı %95'in altındaki günler **dışlanır**; hedefleri 0 ile doldurulmaz, NaN olarak kalır. Seçenekler karşılaştırıldı:

| Tarih | Kapsanan saatler | Ölçüm | Kapsama | Gözlenen kısmi toplam (kWh) | Kapsamayla ölçekleme (kWh) | Profil payıyla ölçekleme (kWh) | Aynı gün-türü ortalaması (kWh) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2016-01-11 | 17:00-23:50 | 42 | %29,2 | 5,74 | 19,68 | 15,91 | 15,99 |
| 2016-05-27 | 00:00-18:00 | 109 | %75,7 | 14,86 | 19,63 | 20,63 | 14,88 |

| Senaryo | Gün sayısı | Ortalama (kWh) | Medyan (kWh) | Min (kWh) | Std (kWh) |
| --- | --- | --- | --- | --- | --- |
| Seçilen: kısmi günleri dışla | 136 | 14,03 | 13,25 | 5,40 | 4,37 |
| Kısmi toplamları olduğu gibi kullan | 138 | 13,97 | 13,25 | 5,40 | 4,39 |
| Kısmi günleri 0 ile doldur (yanlış) | 138 | 13,82 | 13,16 | 0,00 | 4,65 |
| Kapsama oranıyla ölçekle | 138 | 14,11 | 13,35 | 5,40 | 4,39 |

Gerekçe: (1) Sıfırla doldurmak fiziksel olarak imkânsızdır; gece taban yükü bile günde yaklaşık 7,3 kWh eder. Bu seçim dağılımın en düşük değerini 0'a çeker. (2) Kısmi toplamı olduğu gibi kullanmak 2016-01-11 için yalnızca akşam saatlerinin tüketimini (5,74 kWh) gerçek gün gibi gösterir. (3) Kapsama oranıyla ölçekleme, kapsanan saatlerin günlük enerjideki payını yanlış varsayar: 2016-01-11 için kapsanan akşam saatlerin zaman payı %29,2, ama tipik bir günde bu saatlerin enerji payı %36,1. Bu yüzden ölçekleme 19,7 kWh verirken profil payıyla tahmin 15,9 kWh. **Etki:** dışlama, modelleme tablosundan yalnızca iki satır eksiltir: 18 Ocak (lag_7 = 11 Ocak olurdu) ve 2016-05-27 (test setine kısmi bir gün girerdi). İç günlerde kapsama sorunu olmadığından eğitim, doğrulama ve test dönemlerinin içeriği bu karardan etkilenmez.

### 5.4 Günlük tablo

`data/processed/daily_table.csv` her takvim günü için şu kolonları içerir: `n_measurements`, `expected_measurements` (144), `coverage_ratio`, `is_valid_day`, `energy_wh_observed` / `energy_kwh_observed` (kısmi toplam, yalnızca raporlama için), **`daily_energy_wh`**, **`daily_energy_kwh`** (hedef; geçersiz günde NaN), `avg_power_kw`, `lights_kwh` ve günlük hava/iç ortam özetleri (`t_out_mean/min/max/range`, `t_in_mean/min/max/range`, `rh_out_mean/std`, `rh_in_mean/std`, `windspeed_mean`, `press_mean`, `visibility_mean`, `tdewpoint_mean`, `moisture_excess_mean`, `t_in_out_diff`, `hdd`).

## 6. Keşifsel analiz ve iş bulguları

Bu bölümdeki görseller tüm dönemi betimler. Model ve özellik kararlarında yalnızca eğitim ve doğrulama dönemleri kullanıldı (§8).

### 6.1 Zaman serisi

![Şekil 3. Günlük tüketim zaman serisi ve kronolojik bölme](figures/02_gunluk_zaman_serisi.png)

*Şekil 3. Günlük tüketim zaman serisi ve kronolojik bölme*  
**Bulgu:** Günlük tüketimin ortalaması 14,03 kWh, standart sapması 4,37 kWh (değişim katsayısı %31). En yüksek gün 27,15 kWh (4 Nisan 2016, Pazartesi), en düşük gün 5,40 kWh (28 Ocak 2016, Perşembe). Aylık ortalamalar 13,4–14,5 kWh arasında: belirgin bir mevsimsel trend yok, değişkenlik günden güne sıçramalar halinde.  
**Operasyonel anlam:** Tüketim düzeyi dönem boyunca stabil, ancak tek günlük sıçramalar 10 kWh'nin üzerine çıkabiliyor. Bu nedenle tahmin bandı geniş olacaktır. Yoğun günler arka arkaya gelmiyor; bir günün yüksek olması ertesi günün de yüksek olacağı anlamına gelmiyor.

### 6.2 Hedefin dağılımı, çeyrekleri ve aykırı günler

![Şekil 4. Günlük hedefin dağılımı](figures/03_hedef_dagilimi.png)

*Şekil 4. Günlük hedefin dağılımı*  
**Bulgu:** Q1 10,82, medyan 13,25, Q3 16,08 kWh (IQR 5,26 kWh). Dağılım sağa çarpık (çarpıklık 0,84). 4 gün üst çitin (24,0 kWh) üzerinde: 4 Nisan 2016 (Pazartesi, 27,15 kWh), 25 Mart 2016 (Cuma, 25,98 kWh), 22 Nisan 2016 (Cuma, 24,57 kWh), 13 Mayıs 2016 (Cuma, 24,28 kWh). Alt çitin altında gün yok.  
**Operasyonel anlam:** Aykırı günler veri hatası değil, gün içi yoğun yük bloklarıyla oluşan gerçek tüketimdir (§11.4); silinmediler. Planlamada medyan gün ≈ 13,3 kWh, 'yüksek' gün ≥ 16,4 kWh (eğitim dönemi 75. yüzdeliği) olarak okunabilir.

### 6.3 Haftanın günleri ve hafta içi / hafta sonu

| Gün | Ortalama (kWh) | Medyan (kWh) |
| --- | --- | --- |
| Pazartesi | 15,99 | 13,53 |
| Salı | 12,55 | 11,61 |
| Çarşamba | 12,95 | 12,38 |
| Perşembe | 13,02 | 12,22 |
| Cuma | 14,88 | 14,51 |
| Cumartesi | 15,30 | 14,51 |
| Pazar | 13,67 | 12,92 |

![Şekil 5. Haftanın günlerine göre günlük tüketim](figures/04_haftanin_gunleri.png)

*Şekil 5. Haftanın günlerine göre günlük tüketim*  
**Bulgu:** En yüksek ortalama Pazartesi (16,0 kWh), en düşük Salı (12,5 kWh). Hafta sonu ortalaması (14,48 kWh, n=38) hafta içinden (13,85 kWh, n=98) 0,64 kWh yüksek; fark istatistiksel olarak anlamlı değil (permütasyon testi p = 0,45). Pazartesi ve Cuma'nın yayılımı en geniş.  
**Operasyonel anlam:** Bu konutta hafta içi/hafta sonu ayrımı tüketimi güçlü biçimde belirlemiyor. Bir ofiste ise hafta sonu bina büyük ölçüde boş olacağından bu farkın çok daha büyük olması beklenir; bu da ofis verisiyle yeniden eğitimin neden gerekli olduğunu gösteriyor. Pazartesi ve Cuma için planlamada daha geniş tampon bırakılmalı.

### 6.4 Gün içi profil

![Şekil 6. Saat × haftanın günü ortalama cihaz gücü](figures/06_saatlik_profil_isi_haritasi.png)

*Şekil 6. Saat × haftanın günü ortalama cihaz gücü*  
**Bulgu:** Gece (00–06) taban yükü ≈ 0,30 kW. Gündüz ilk tepe 11:00 civarında (0,79 kW), en yüksek tepe ise akşam 18:00'de (1,14 kW). En yoğun hücre Perşembe 18:00 (1,31 kW). 17:00–20:59 aralığının günlük enerjideki payı %27.  
**Operasyonel anlam:** Gece taban yükü günde ≈ 7,3 kWh eder; bu, ortalama günlük tüketimin %52 kadarıdır ve bekleme modundaki cihazlar için tasarruf incelemesinin doğal başlangıç noktasıdır. Yoğun gün hazırlığında 17:00–20:00 penceresi ve gündüzkü uzun yüksek güç blokları izlenmelidir.

### 6.5 Hava koşulları, aydınlatma ve tüketim

![Şekil 7. Hava ve aydınlatma ile günlük tüketim ilişkisi](figures/05_hava_tuketim_iliskisi.png)

*Şekil 7. Hava ve aydınlatma ile günlük tüketim ilişkisi*  
**Bulgu:** Dış sıcaklıkla ilişki çok zayıf (aynı gün ρ = -0,09, önceki gün ρ = -0,07). Aydınlatmanın aynı gün ilişkisi zayıf-orta (ρ = 0,33); ikisinin ortak nedeni muhtemelen evde bulunma ve aktivite. Ancak tahmin anında bilinen önceki günün aydınlatmasıyla ilişki kayboluyor (ρ = 0,07). HDD (ρ = 0,09), nem fazlası (ρ = 0,16) ve basınç (ρ = -0,14) için de aynı gün ilişkisi zayıf.  
**Operasyonel anlam:** Bu veri ve dönemde hava, günlük cihaz tüketiminin güçlü bir öncü göstergesi değil. Aydınlatma tüketimle eşzamanlı ama önceden bilinmiyor. Bu yüzden hava ve aydınlatma özelliklerinin tahmine katkısının sınırlı kalması beklenir; bu beklenti §9.5'te test edildi.

### 6.6 Geçmiş tüketimin sinyal gücü

![Şekil 8. Otokorelasyon ve dünkü-bugünkü tüketim ilişkisi](figures/07_otokorelasyon.png)

*Şekil 8. Otokorelasyon ve dünkü-bugünkü tüketim ilişkisi*  
**Bulgu:** Dünkü ve bugünkü tüketim arasındaki korelasyon r = 0,10 (R² = 0,010): dünkü değerin açıkladığı varyans payı yalnızca %1,0. 7. gecikme 0,12; 2–6. gecikmeler hafif negatif (en düşük -0,15). Hiçbir gecikme ±0,17 anlamlılık sınırını geçmiyor.  
**Operasyonel anlam:** Geçmiş gün tüketimi ertesi gün için zayıf bir sinyal. 'Dün yüksekti, bugün de yüksek olur' varsayımı bu veride geçerli değil. Hafif negatif gecikmeler, yoğun bir günün ardından birkaç gün daha düşük tüketim görülen bir telafi örüntüsüne işaret ediyor olabilir.

### 6.7 Keşifsel analizden iş bulguları

- **İş sorusu 1 (ne zaman ve hangi koşullarda yükseliyor?):** Mevsimsel bir yükselme yok (aylık ortalamalar 13,4–14,5 kWh). Yükselişler tekil günlerde görülüyor: Pazartesi, Cumartesi ve Cuma ortalamaları daha yüksek. Gün içinde akşam (17–20) tepesi belirgin. Yüksek günler, gün boyu tekrarlanan yüksek güç bloklarıyla oluşuyor (§11.4). Dış sıcaklıkla anlamlı ilişki yok; aydınlatmayla aynı gün pozitif ilişki var.
- **İş sorusu 2 (geçmiş gün sinyali ne kadar güçlü?):** Zayıf. r(t, t−1) = 0,10; naive lag_1 baseline'ı geliştirme döneminde en kötü yöntem oldu (MAE 4,57 kWh). Geçmişin birkaç özeti birlikte, düzenlileştirilmiş bir modelde kullanıldığında fayda sağlanıyor (§9).

## 7. Özellik mühendisliği

### 7.1 Tahmin anı ve kullanılabilirlik ilkesi

Hedef gün *t* için tahmin, *t−1* gününün son ölçümünden (23:50) sonra üretilir. Bu nedenle tüm üretim özellikleri ya takvimden önceden bilinir (hedef günün haftanın günü, tatil) ya da *t−1* ve öncesindeki günlerden hesaplanır. Hedef günün iç ortam, aydınlatma veya hava ölçümleri hiçbir üretim modelinde kullanılmadı. Gelecekteki bir değeri geçmiş satıra taşıyan negatif kaydırma (`shift` ile eksi argüman) kodda yoktur (§7.5).

### 7.2 Özellik grupları ve veri sözlüğü

| Özellik | Grup | Kaynak kolonlar | Formül | Birim | Tahmin anında |
| --- | --- | --- | --- | --- | --- |
| day_of_week | Takvim | date | hedef günün haftanın günü (0=Pzt ... 6=Paz); modelde one-hot | kategori | Evet: takvimden önceden bilinir |
| is_weekend | Takvim | date | 1[day_of_week >= 5] | 0/1 | Evet: takvimden önceden bilinir |
| is_holiday | Takvim | date | 1[hedef gün Belçika resmî tatili] (holidays paketi, ülke=BE) | 0/1 | Evet: takvimden önceden bilinir |
| month / season | Takvim (yalnızca EDA) | date | ay numarası; mevsim = Kış (Ara-Şub), İlkbahar (Mar-May) | kategori | Evet: takvimden önceden bilinir; modele alınmadı (test ayı Mayıs eğitimde yok) |
| lag_1 | Geçmiş tüketim | Appliances | y(t-1); y(d) = Σ Appliances(d) / 1000 | kWh | Evet: D günü 23:50 ölçümünden sonra bilinir |
| lag_7 | Geçmiş tüketim | Appliances | y(t-7) (geçen haftanın aynı günü) | kWh | Evet: D günü 23:50 ölçümünden sonra bilinir |
| roll3_mean / roll3_std / roll3_max | Geçmiş tüketim | Appliances | y(t-3..t-1) ortalama / std (ddof=1) / max | kWh | Evet: D günü 23:50 ölçümünden sonra bilinir |
| roll7_mean / roll7_std / roll7_max | Geçmiş tüketim | Appliances | y(t-7..t-1) ortalama / std (ddof=1) / max | kWh | Evet: D günü 23:50 ölçümünden sonra bilinir |
| prev_t_out_mean / _min / _max / _range | Hava (önceki gün) | T_out | t-1 gününün T_out ortalama / min / max / (max-min) | °C | Evet: D günü 23:50 ölçümünden sonra bilinir |
| prev_rh_out_mean / prev_rh_out_std | Hava (önceki gün) | RH_out | t-1 gününün dış nem ortalaması / standart sapması | % | Evet: D günü 23:50 ölçümünden sonra bilinir |
| prev_windspeed_mean, prev_press_mean, prev_visibility_mean, prev_tdewpoint_mean | Hava (önceki gün) | Windspeed, Press_mm_hg, Visibility, Tdewpoint | t-1 günü ortalamaları | m/s, mm Hg, km, °C | Evet: D günü 23:50 ölçümünden sonra bilinir |
| prev_hdd (türetilmiş) | Hava (önceki gün) | T_out | Tm <= 15 °C ise 18 - Tm, değilse 0 (Eurostat ısıtma derece-gün); Tm = t-1 günü T_out ortalaması | °C·gün | Evet: D günü 23:50 ölçümünden sonra bilinir |
| prev_t_in_mean / _min / _max / _range | İç ortam (önceki gün) | T1, T2, T3, T4, T5, T7, T8, T9 | 10 dk'lık iç ortam ortalaması (8 oda) -> t-1 günü ortalama / min / max / aralık | °C | Evet: D günü 23:50 ölçümünden sonra bilinir |
| prev_rh_in_mean / prev_rh_in_std | İç ortam (önceki gün) | RH_1, RH_2, RH_3, RH_4, RH_5, RH_7, RH_8, RH_9 | 10 dk'lık iç nem ortalaması -> t-1 günü ortalama / std | % | Evet: D günü 23:50 ölçümünden sonra bilinir |
| prev_t_in_out_diff (türetilmiş) | İç ortam (önceki gün) | T1-T5, T7-T9, T_out | t_in_mean(t-1) - t_out_mean(t-1) | °C | Evet: D günü 23:50 ölçümünden sonra bilinir |
| prev_moisture_excess (türetilmiş) | İç ortam (önceki gün) | T1-T5, T7-T9, RH_1-RH_5, RH_7-RH_9, T_out, RH_out | ortalama[AH_iç - AH_dış], AH = 216,7·(RH/100·6,112·e^(17,62T/(243,12+T)))/(273,15+T) | g/m³ | Evet: D günü 23:50 ölçümünden sonra bilinir |
| prev_lights_kwh | Operasyon (önceki gün) | lights | Σ lights(t-1) / 1000 | kWh | Evet: D günü 23:50 ölçümünden sonra bilinir |
| tgt_* (9 değişken) | Senaryo (üretimde yok) | T_out, RH_out, Windspeed, Press_mm_hg, Visibility, Tdewpoint | hedef gün t'nin gerçekleşen dış hava özetleri (mükemmel hava tahmini varsayımı) | çeşitli | Hayır: hedef günün kendi ölçümü (yalnızca senaryo) |

| Özellik seti | İçerik | Girdi kolonu | Seçime uygun |
| --- | --- | --- | --- |
| F1_gecmis | F1: geçmiş tüketim | 8 | Evet |
| F2_gecmis_takvim | F2: F1 + takvim | 11 | Evet |
| F3_gecmis_takvim_hava | F3: F2 + hava ve iç ortam (önceki gün) | 30 | Evet |
| F4_tam | F4: F3 + aydınlatma (önceki gün) | 31 | Evet |
| S_mukemmel_hava_tahmini | Senaryo: F4 + hedef günün gerçekleşen dış havası (mükemmel hava tahmini varsayımı) | 40 | Hayır (senaryo) |

### 7.3 Fiziksel gerekçeli türetilmiş değişkenler

- **`prev_hdd` — ısıtma derece-gün (Eurostat tanımı):** Tm ≤ 15 °C ise HDD = 18 − Tm, aksi halde 0. Binanın ısı kaybı, iç-dış sıcaklık farkıyla orantılıdır (Q ≈ U·A·ΔT). Soğuk günlerde ısıtmaya yardımcı elektrikli yükler ve iç mekânda geçirilen süre artabilir.
- **`prev_moisture_excess` — iç nem fazlası (g/m³):** İç ve dış mutlak nem farkıdır. Mutlak nem Magnus formülüyle hesaplandı: AH = 216,7 · e / (273,15 + T), e = RH/100 · 6,112 · exp(17,62·T / (243,12 + T)). Solunum, yemek pişirme, duş ve çamaşır kurutma iç mekâna su buharı ekler. Bu büyüklük, EN ISO 13788 Ek A'daki iç nem yükü sınıflarının dayandığı değerdir ve doluluk/aktivite için dolaylı bir göstergedir.
- **`prev_t_in_out_diff` (°C):** İç ortalama sıcaklık ile dış ortalama sıcaklığın farkıdır; bina kabuğundan ısı kaybını yönlendiren büyüklüktür.

### 7.4 Kullanılmayan kolonlar ve takvim notu

- `rv1`: Veri sahibinin eklediği rastgele değişken; tahmin gücü tasarım gereği yoktur.
- `rv2`: rv1 ile birebir aynı (tüm satırlarda eşit); rastgele değişken.
- `T6`: Bina dışı kuzey cephe sensörü; istasyon sıcaklığı (T_out) ile r≈0,98 ve güneşlenmeden etkilenebilir; dış sıcaklık için T_out kullanıldı.
- `RH_6`: Fiziksel olarak şüpheli düşük değerler (%1 tabanı) içeriyor; dış nem için istasyonun RH_out değeri kullanıldı.
- `month` / `season` günlük tabloda üretildi ancak modele alınmadı. Kronolojik bölmede test ayı (Mayıs) eğitimde hiç görülmediğinden ay etkisi öğrenilemez; ay değişkeni dönemsel trendle de karışır. Tatil göstergesi `holidays` paketiyle Belçika için türetildi; eğitim döneminde yalnızca Paskalya Pazartesisi (ve Paskalya Pazarı) olduğundan etkisi sınırlıdır.

### 7.5 Sızıntı (leakage) denetimi

Her üretim özelliği üç katmanlı denetimden geçti. (1) **Bağımsız yeniden hesaplama:** özellik, konumsal kaydırma kullanılmadan, tarih aramasıyla yalnızca *t−1* ve öncesinden yeniden hesaplandı ve tablodaki değerle karşılaştırıldı. (2) **Pertürbasyon testi:** 12 kesim gününde (c), c 00:00'dan itibaren **tüm** ham ölçümler rastgele bozuldu ve %25'i silindi. Hedef gün ≤ c olan satırlarda hiçbir üretim özelliği değişmemeli. Kontrol olarak, hedef günün kendi ölçümlerine dayanan senaryo özellikleri 12/12 kesimde değişti; bu, testin sızıntıyı yakalayabildiğini gösterir. (3) **Statik tarama:** kaynak kod ve notebook'taki tüm `.shift()` çağrıları AST ile bulundu; 9 çağrının hepsinin argümanı pozitif sabit.

| Özellik | Grup | Yeniden hesap. kontrol | Uyuşmazlık | Pertürbasyon kontrol | Değişen değer | Sonuç |
| --- | --- | --- | --- | --- | --- | --- |
| lag_1 | Geçmiş tüketim | 129 | 0 | 780 | 0 | GEÇTİ |
| lag_7 | Geçmiş tüketim | 129 | 0 | 780 | 0 | GEÇTİ |
| roll3_mean | Geçmiş tüketim | 129 | 0 | 780 | 0 | GEÇTİ |
| roll3_std | Geçmiş tüketim | 129 | 0 | 780 | 0 | GEÇTİ |
| roll3_max | Geçmiş tüketim | 129 | 0 | 780 | 0 | GEÇTİ |
| roll7_mean | Geçmiş tüketim | 129 | 0 | 780 | 0 | GEÇTİ |
| roll7_std | Geçmiş tüketim | 129 | 0 | 780 | 0 | GEÇTİ |
| roll7_max | Geçmiş tüketim | 129 | 0 | 780 | 0 | GEÇTİ |
| is_weekend | Takvim | 129 | 0 | 780 | 0 | GEÇTİ |
| day_of_week | Takvim | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_t_out_mean | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_t_out_min | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_t_out_max | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_t_out_range | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_rh_out_mean | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_rh_out_std | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_windspeed_mean | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_press_mean | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_visibility_mean | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_tdewpoint_mean | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_hdd | Hava (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_t_in_mean | İç ortam (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_t_in_min | İç ortam (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_t_in_max | İç ortam (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_t_in_range | İç ortam (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_rh_in_mean | İç ortam (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_rh_in_std | İç ortam (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_t_in_out_diff | İç ortam (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_moisture_excess | İç ortam (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| prev_lights_kwh | Operasyon (önceki gün) | 129 | 0 | 780 | 0 | GEÇTİ |
| is_holiday | Takvim | 129 | 0 | 780 | 0 | GEÇTİ |

| Dosya | Satır | Çağrı | Argüman | Durum |
| --- | --- | --- | --- | --- |
| features.py | 193 | y.shift(1) | 1 | GEÇTİ |
| features.py | 195 | y.shift(7) | 7 | GEÇTİ |
| features.py | 203 | daily[list(dict.fromkeys(prev_map.values()))].shift(1) | 1 | GEÇTİ |
| features.py | 209 | valid_f.shift(1) | 1 | GEÇTİ |
| features.py | 210 | daily['coverage_ratio'].shift(1) | 1 | GEÇTİ |
| features.py | 211 | valid_f.shift(1) | 1 | GEÇTİ |
| plots.py | 181 | y.shift(1) | 1 | GEÇTİ |
| plots.py | 339 | full[col].shift(1) | 1 | GEÇTİ |
| plots.py | 418 | y.shift(1) | 1 | GEÇTİ |

### 7.6 Eğitim döneminde özellik–hedef ilişkisi

![Şekil 9. Üretim özelliklerinin hedefle sıra korelasyonu (yalnızca eğitim)](figures/09_ozellik_korelasyonlari_egitim.png)

*Şekil 9. Üretim özelliklerinin hedefle sıra korelasyonu (yalnızca eğitim)*  
**Bulgu:** Eğitim döneminde (88 gün) sayısal üretim özelliklerinden yalnızca prev_press_mean (ρ = -0,24) ±0,21 sınırını geçiyor. Bu kadar çok testte bir özelliğin sınırı geçmesi şans eseri de beklenebilir. Geçmiş tüketim özelliklerinin hedefle ilişkisi |ρ| ≤ 0,13.  
**Operasyonel anlam:** Hiçbir özellik tek başına güçlü bir öncü değil; modelden büyük doğruluk sıçraması beklenmemeli. Arama alanının küçük tutulması ve güçlü düzenlileştirme (Ridge) bu yüzden önemli.

## 8. Zaman bazlı doğrulama tasarımı

### 8.1 Kronolojik bölme

| Bölüm | Gün | Oran | Başlangıç | Bitiş |
| --- | --- | --- | --- | --- |
| Eğitim | 88 | %68,2 | 2016-01-19 | 2016-04-15 |
| Doğrulama | 21 | %16,3 | 2016-04-16 | 2016-05-06 |
| Final test | 20 | %15,5 | 2016-05-07 | 2016-05-26 |

Bölümler arasında kesişim yoktur: eğitim sonu (2016-04-15) < doğrulama başı (2016-04-16), doğrulama sonu (2016-05-06) < test başı (2016-05-07). Rastgele bölme kullanılmadı. Gecikme özellikleri önceki bölümün gerçekleşen değerlerini okuyabilir (ör. doğrulamanın ilk günü için lag_1 eğitimin son günüdür); bu, tahmin anında bilinen bilgidir ve sızıntı değildir.

### 8.2 Geliştirme katları (expanding window)

Doğrulama dönemi tek başına 21 gündür ve model seçimi için gürültülüdür. Bu yüzden her aday, eğitim dönemi içinde 4 iç kat (`TimeSeriesSplit`, her biri 10 gün) ve doğrulama katında değerlendirildi. Toplam 61 örneklem-dışı gün elde edildi. Her katta model ve ön işleme yalnızca o katın eğitim satırlarıyla fit edildi.

| Kat | Eğitim başlangıç | Eğitim bitiş | Eğitim gün | Değerlendirme başlangıç | Değerlendirme bitiş | Değerlendirme gün |
| --- | --- | --- | --- | --- | --- | --- |
| iç-1 | 2016-01-19 | 2016-03-06 | 48 | 2016-03-07 | 2016-03-16 | 10 |
| iç-2 | 2016-01-19 | 2016-03-16 | 58 | 2016-03-17 | 2016-03-26 | 10 |
| iç-3 | 2016-01-19 | 2016-03-26 | 68 | 2016-03-27 | 2016-04-05 | 10 |
| iç-4 | 2016-01-19 | 2016-04-05 | 78 | 2016-04-06 | 2016-04-15 | 10 |
| doğrulama | 2016-01-19 | 2016-04-15 | 88 | 2016-04-16 | 2016-05-06 | 21 |

### 8.3 Ön işleme `Pipeline` içinde, yalnızca eğitimde fit

```text
Pipeline([
  ("preprocess", ColumnTransformer([
      ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler",  StandardScaler())]),        # ağaç modellerinde scaler yok
       <sayısal özellikler>),
      ("cat", OneHotEncoder(categories=[0..6], handle_unknown="ignore"), ["day_of_week"])])),
  ("model", Ridge | ElasticNet | RandomForestRegressor | HistGradientBoostingRegressor)])
```

Dondurulmuş final modeller (`artifacts/models/*.joblib`) yalnızca eğitim döneminde fit edildi. `src/validate.py`, kayıtlı her pipeline'da imputer medyanlarının ve scaler ortalamalarının eğitim dönemi istatistikleriyle birebir eşleştiğini, eğitim+doğrulama istatistiklerinden ise farklı olduğunu doğrular (`reports/validation_results.md`, V09).

### 8.4 Test setinin kullanımı

`src/train.py` test satırlarını hiç yüklemez. Seçim, `artifacts/selection.json` dosyasına 2026-12-18 13:13:53 UTC'de yazıldı. Bu dosyada seçimde kullanılan son tarih 2016-05-06, test başlangıcı ise 2016-05-07 olarak kayıtlıdır. `src/evaluate.py` test satırlarını ilk kez 2026-12-18 13:13:53 UTC'de yükledi ve dondurulmuş modellerle tek bir değerlendirme adımında yalnızca `predict` çağırdı. Seçim dosyasının SHA-256 özeti test kaydına yazıldı; test sonuçları hiçbir karara geri beslenmedi.

### 8.5 Seçim kuralı ve eşik kararları

- **Seçim kuralı (önceden tanımlı):** Aday = (model ailesi x üretim özellik seti) için geliştirme MAE'si en düşük ayar. En düşük geliştirme MAE'sinin %2 yakınındaki adaylar arasından en basit aile (Ridge/ElasticNet < RandomForest < HGB), sonra en az özellik, sonra en düşük MAE seçilir.
- **Yüksek / düşük tüketim eşikleri:** eğitim hedefinin 75. ve 25. yüzdelikleri: ≥ 16,40 kWh ve ≤ 11,09 kWh.
- **%80 tahmin aralığı:** seçilen modelin 61 geliştirme günündeki örneklem-dışı hatalarının (gerçek − tahmin) 10. ve 90. yüzdelikleri: tahmin -3,81 / +6,21 kWh (geliştirmede kapsama %80,3).
- **Yayın kapısı eşikleri:** önceki gün kapsaması ≥ %95, son 7 günün tamamı geçerli, sayaç değerleri [0, 1.500] Wh / 10 dk. Tahmin eğitim aralığı dışındaysa veya dünkü tüketim eğitim IQR çitlerinin dışındaysa durum İNSAN İNCELEMESİ olur.

## 9. Baseline ve model karşılaştırması

### 9.1 Baseline'lar

- **Naive lag_1:** tahmin = dünkü tüketim.
- **Naive lag_7 (mevsimsel naive):** tahmin = geçen haftanın aynı günü.
- **MA7:** tahmin = son 7 günün ortalaması. Operasyonda kolayca uygulanabilen, güçlü bir basit kuraldır.

Ödevdeki naive tanımına uyan iki baseline'dan geliştirme döneminde daha iyi olan **lag_7** birincil naive referans olarak seçildi (bu seçim de testten önce yapıldı). İyileşmeler hem bu referansa hem MA7'ye göre raporlandı.

### 9.2 Modeller ve sınırlı hiperparametre araması

| Model | Arama alanı | Sabit ayarlar | Ayar / özellik seti | Gerekçe |
| --- | --- | --- | --- | --- |
| Ridge | alpha ∈ {0,3 · 1 · 3 · 10 · 30 · 100 · 300 · 1000} | - | 8 | Az veri (48–88 gün) ve birbiriyle ilişkili gecikme özellikleri: büzülme gücü ana ayar. |
| ElasticNet | alpha ∈ {0,03 · 0,1 · 0,3 · 1}; l1_ratio ∈ {0,2 · 0,5 · 0,8} | max_iter=50000 | 12 | L1/L2 dengesi: hangi özellik gruplarının sıfırlandığını görmek için. |
| RandomForest | max_depth ∈ {3 · 5 · None}; min_samples_leaf ∈ {3 · 8} | n_estimators=300, max_features=0,5, n_jobs=-1 | 6 | Derinlik ve yaprak büyüklüğü küçük veride varyansı kontrol eden iki ayar. |
| HistGradientBoosting | learning_rate ∈ {0,03 · 0,1}; max_depth ∈ {2 · 3} | max_iter=150, min_samples_leaf=8, l2_regularization=1, early_stopping=False | 4 | Sığ ağaçlar ve iki öğrenme hızı: aşırı öğrenmeyi sınırlamak için. |

Her ayar 4 üretim özellik setinin her biriyle denendi (Ridge ve RandomForest ayrıca senaryo setiyle). Toplam **134 ayar** 52 saniyede değerlendirildi. Tüm ayarların sonuçları `reports/tables/hiperparametre_aramasi.csv` dosyasındadır.

### 9.3 Deney tablosu

Her satır, ilgili (model, özellik seti) için geliştirme MAE'si en düşük ayardır. *Gel.* = 61 günlük havuzlanmış örneklem-dışı değerlendirme; *İç-CV* = eğitim içi 4 kat (40 gün); *Doğr.* = doğrulama katı (21 gün). Eğitim süresi, final modelin eğitim döneminde fit süresidir (saniye).

| Deney | Tür | Model | Özellik seti | Girdi | Hiperparametre | Izgara | Eğitim süresi (s) | Gel. MAE | Gel. RMSE | Gel. WAPE % | Gel. ort. hata | İç-CV MAE | Doğr. MAE | Yüksek gün MAE | Naive'e göre % | MA7'ye göre % | Seçildi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | baseline | Naive lag_1 | - | 1 | - | 1 | 0,000 | 4,57 | 6,12 | 32,5 | -0,03 | 5,40 | 2,99 | 9,14 | -10,5 | -21,6 |  |
| E02 | baseline | Naive lag_7 | - | 1 | - | 1 | 0,000 | 4,14 | 5,93 | 29,4 | 0,06 | 4,86 | 2,75 | 6,97 | 0,0 | -10,1 |  |
| E03 | baseline | MA7 | - | 1 | - | 1 | 0,000 | 3,76 | 4,96 | 26,7 | 0,03 | 4,12 | 3,07 | 8,58 | 9,1 | 0,0 |  |
| E04 | aday | Ridge | F1 | 8 | alpha=30 | 8 | 0,005 | 3,32 | 4,40 | 23,5 | -0,28 | 3,76 | 2,48 | 7,87 | 19,8 | 11,8 | ✔ |
| E05 | aday | Ridge | F2 | 11 | alpha=30 | 8 | 0,005 | 3,40 | 4,43 | 24,1 | -0,27 | 3,74 | 2,74 | 7,84 | 17,9 | 9,7 |  |
| E06 | aday | Ridge | F3 | 30 | alpha=30 | 8 | 0,006 | 3,48 | 4,71 | 24,7 | -0,35 | 3,88 | 2,72 | 8,13 | 15,8 | 7,4 |  |
| E07 | aday | Ridge | F4 | 31 | alpha=30 | 8 | 0,005 | 3,50 | 4,78 | 24,9 | -0,49 | 3,91 | 2,73 | 8,39 | 15,4 | 6,9 |  |
| E08 | senaryo | Ridge | S | 40 | alpha=30 | 8 | – | 3,43 | 4,83 | 24,3 | -0,78 | 3,93 | 2,47 | 8,60 | 17,2 | 8,9 |  |
| E09 | aday | ElasticNet | F1 | 8 | alpha=0,30, l1_ratio=0,20 | 12 | 0,004 | 3,35 | 4,44 | 23,8 | -0,29 | 3,79 | 2,52 | 7,90 | 18,9 | 10,8 |  |
| E10 | aday | ElasticNet | F2 | 11 | alpha=0,30, l1_ratio=0,20 | 12 | 0,005 | 3,41 | 4,44 | 24,2 | -0,27 | 3,74 | 2,78 | 7,79 | 17,5 | 9,3 |  |
| E11 | aday | ElasticNet | F3 | 30 | alpha=0,30, l1_ratio=0,20 | 12 | 0,006 | 3,50 | 4,77 | 24,8 | -0,40 | 3,91 | 2,70 | 8,14 | 15,5 | 7,0 |  |
| E12 | aday | ElasticNet | F4 | 31 | alpha=1, l1_ratio=0,80 | 12 | 0,005 | 3,51 | 4,54 | 25,0 | -0,21 | 3,82 | 2,94 | 8,08 | 15,0 | 6,5 |  |
| E13 | aday | RandomForest | F1 | 8 | max_depth=3, min_samples_leaf=8 | 6 | 0,229 | 3,50 | 4,45 | 24,9 | -0,05 | 3,94 | 2,68 | 7,61 | 15,3 | 6,8 |  |
| E14 | aday | RandomForest | F2 | 11 | max_depth=None, min_samples_leaf=8 | 6 | 0,232 | 3,53 | 4,50 | 25,1 | -0,10 | 3,92 | 2,79 | 7,78 | 14,7 | 6,1 |  |
| E15 | aday | RandomForest | F3 | 30 | max_depth=3, min_samples_leaf=8 | 6 | 0,257 | 3,66 | 4,57 | 26,0 | 0,01 | 4,03 | 2,97 | 7,78 | 11,4 | 2,5 |  |
| E16 | aday | RandomForest | F4 | 31 | max_depth=3, min_samples_leaf=8 | 6 | 0,244 | 3,68 | 4,57 | 26,1 | 0,06 | 4,05 | 2,98 | 7,70 | 11,0 | 2,1 |  |
| E17 | senaryo | RandomForest | S | 40 | max_depth=3, min_samples_leaf=8 | 6 | – | 3,67 | 4,58 | 26,0 | -0,05 | 4,04 | 2,97 | 7,82 | 11,3 | 2,4 |  |
| E18 | aday | HistGradientBoosting | F1 | 8 | learning_rate=0,03, max_depth=2 | 4 | 0,031 | 3,51 | 4,39 | 24,9 | 0,17 | 4,12 | 2,33 | 6,47 | 15,2 | 6,7 |  |
| E19 | aday | HistGradientBoosting | F2 | 11 | learning_rate=0,03, max_depth=2 | 4 | 0,035 | 3,73 | 4,60 | 26,5 | 0,16 | 4,21 | 2,83 | 6,93 | 9,8 | 0,7 |  |
| E20 | aday | HistGradientBoosting | F3 | 30 | learning_rate=0,03, max_depth=2 | 4 | 0,045 | 3,96 | 4,76 | 28,2 | 0,43 | 4,35 | 3,24 | 6,88 | 4,1 | -5,5 |  |
| E21 | aday | HistGradientBoosting | F4 | 31 | learning_rate=0,03, max_depth=2 | 4 | 0,048 | 3,98 | 4,78 | 28,3 | 0,41 | 4,37 | 3,24 | 6,98 | 3,7 | -5,9 |  |

### 9.4 Model karşılaştırma görseli

![Şekil 10. Geliştirme dönemi MAE ile model karşılaştırması](figures/10_model_karsilastirma_gelistirme.png)

*Şekil 10. Geliştirme dönemi MAE ile model karşılaştırması*  
**Bulgu:** En düşük geliştirme MAE'si Ridge · F1: geçmiş tüketim (3,32 kWh). En iyi ElasticNet 3,35, RandomForest 3,50, HistGradientBoosting 3,51 kWh. Tüm model aileleri en iyi sonucu yalnızca geçmiş tüketimle (F1) veriyor. Basit kurallar: MA7 3,76, naive lag_7 4,14, naive lag_1 4,57 kWh.  
**Operasyonel anlam:** Bu veri miktarında daha karmaşık modeller ve daha fazla sensör verisi doğruluk getirmedi. Seçilen model yalnızca enerji sayacına bağlı olduğundan sensör arızalarına karşı da en dayanıklı seçenektir.

### 9.5 Hava ve aydınlatma doğruluğu artırıyor mu? (özellik grubu katkısı)

Geliştirme MAE'si (kWh), model ailesi × özellik seti:

| Model | F1 geçmiş | F2 +takvim | F3 +hava/iç ortam | F4 +aydınlatma | Senaryo: +hedef gün havası |
| --- | --- | --- | --- | --- | --- |
| ElasticNet | 3,354 | 3,410 | 3,497 | 3,514 | – |
| HistGradientBoosting | 3,507 | 3,732 | 3,965 | 3,982 | – |
| RandomForest | 3,503 | 3,528 | 3,663 | 3,680 | 3,668 |
| Ridge | 3,316 | 3,395 | 3,481 | 3,501 | 3,425 |

**Sonuç (İş sorusu 3):** Hayır. Ridge için F1 → F3 (önceki günün hava ve iç ortamı) MAE'yi 3,316 → 3,481 kWh, F4 (aydınlatma eklendi) 3,501 kWh yaptı. Diğer ailelerde de yön aynı. Hedef günün **gerçekleşen** dış havası bile (mükemmel hava tahmini senaryosu; üretimde mevcut değil) eklendiğinde MAE 3,425 kWh oldu; bu değer F1'in üstünde. Yani bu veride bir hava tahmini servisini entegre etmenin kanıtlanmış bir faydası yok. Aydınlatma tüketimle aynı gün ilişkili, ancak önceki günün aydınlatması öncü gösterge değil.

### 9.6 Seçim kararı: çok ölçütlü değerlendirme

| Deney | Aday | Gel. MAE | Gel. RMSE | Yüksek gün MAE | Naive'e göre % | Açıklanabilirlik | Veri bağımlılığı | Karar |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E04 | Ridge · F1: geçmiş tüketim | 3,32 | 4,40 | 7,87 | 19,8 | Yüksek (doğrusal, katsayılar okunur) | Yalnızca enerji sayacı | Seçildi |
| E09 | ElasticNet · F1: geçmiş tüketim | 3,35 | 4,44 | 7,90 | 18,9 | Yüksek (doğrusal, seyrek) | Yalnızca enerji sayacı | Tolerans içinde; aynı karmaşıklık, daha yüksek MAE |
| E13 | RandomForest · F1: geçmiş tüketim | 3,50 | 4,45 | 7,61 | 15,3 | Orta (özellik önemi, yerel açıklama yaklaşık) | Yalnızca enerji sayacı | Elendi (MAE en iyinin %2 toleransı dışında) |
| E18 | HistGradientBoosting · F1: geçmiş tüketim | 3,51 | 4,39 | 6,47 | 15,2 | Düşük-orta | Yalnızca enerji sayacı | Elendi (MAE en iyinin %2 toleransı dışında) |
| E03 | Basit kural: son 7 gün ortalaması (roll7_mean) | 3,76 | 4,96 | 8,58 | 9,1 | Çok yüksek (kural) | Yalnızca enerji sayacı | Referans (baseline) |

Seçilen model hem en düşük geliştirme MAE ve RMSE'sine hem de en yüksek açıklanabilirliğe sahip. Ayrıca en az veri bağımlılığına sahip olduğundan veri kalitesi kapısından en az etkilenir. Yüksek günlerdeki hatası (7,87 kWh) naive lag_7'ninkinden (6,97) daha yüksektir. Bunun nedeni, modelin ortalamaya doğru büzülmesidir. Bu ödünleşim §11'de ele alındı ve operasyonel önerilere yansıtıldı.

## 10. Final test sonuçları

Test dönemi: 2016-05-07 – 2016-05-26 (20 gün; ortalama gerçek tüketim 13,68 kWh, aralık 9,32–24,28 kWh).

### 10.1 Metrikler

WAPE = Σ|hata| / Σ|gerçek| × 100. MAPE yerine WAPE kullanıldı, çünkü MAPE sıfıra yakın gerçek değerlerde patlar ve düşük günleri aşırı ağırlıklandırır. Bu veride günlük tüketim hiçbir zaman sıfıra yakın değil (en düşük 5,4 kWh); yine de toplam hacme göre ağırlıklı WAPE, bütçe yorumuna doğrudan karşılık gelir.

| Deney | Model | MAE (kWh) | RMSE (kWh) | WAPE % | Ort. hata (kWh) | Fazla tahmin payı % | Medyan MH (kWh) | En büyük MH (kWh) | MAE iyileşme vs naive % | MAE iyileşme vs MA7 % | RMSE iyileşme vs naive % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E04 | Ridge · F1: geçmiş tüketim | 3,41 | 4,29 | 24,9 | 0,67 | 65 | 2,88 | 8,93 | 9,4 | -3,0 | 24,2 |
| E02 | Mevsimsel naive: geçen haftanın aynı günü (lag_7) | 3,76 | 5,66 | 27,5 | -0,64 | 45 | 1,93 | 14,96 | 0,0 | -13,7 | 0,0 |
| E03 | Basit kural: son 7 gün ortalaması (roll7_mean) | 3,31 | 4,71 | 24,2 | -0,60 | 50 | 2,09 | 12,68 | 12,1 | 0,0 | 16,7 |
| E01 | Naive: dünkü tüketim (lag_1) | 4,20 | 5,97 | 30,7 | -0,33 | 60 | 2,36 | 13,96 | -11,6 | -26,9 | -5,4 |

**Ortalama hata ve yön:** +0,67 kWh. Seçilen model test döneminde ortalamada fazla tahmin yaptı; tahminin gerçeğin üzerinde kaldığı günlerin payı %65. Ancak hata dağılımı asimetrik: çok sayıda küçük fazla tahmin ve az sayıda büyük eksik tahmin var (§10.5). MH = mutlak hata.

Seçim sonrası bilgi amaçlı, aynı tek değerlendirme adımında tüm dondurulmuş adayların test sonuçları (karar için kullanılmadı):

| Deney | Aday | MAE (kWh) | RMSE (kWh) | Ort. hata (kWh) |
| --- | --- | --- | --- | --- |
| E04 | Ridge · F1: geçmiş tüketim | 3,41 | 4,29 | 0,67 |
| E05 | Ridge · F2: F1 + takvim | 3,50 | 4,37 | 0,72 |
| E06 | Ridge · F3: F2 + hava ve iç ortam (önceki gün) | 4,21 | 4,85 | 1,90 |
| E07 | Ridge · F4: F3 + aydınlatma (önceki gün) | 4,13 | 4,78 | 1,82 |
| E09 | ElasticNet · F1: geçmiş tüketim | 3,41 | 4,30 | 0,71 |
| E10 | ElasticNet · F2: F1 + takvim | 3,50 | 4,39 | 0,72 |
| E11 | ElasticNet · F3: F2 + hava ve iç ortam (önceki gün) | 4,17 | 4,83 | 1,84 |
| E12 | ElasticNet · F4: F3 + aydınlatma (önceki gün) | 3,36 | 4,35 | 0,40 |
| E13 | RandomForest · F1: geçmiş tüketim | 3,30 | 4,25 | 0,59 |
| E14 | RandomForest · F2: F1 + takvim | 3,25 | 4,24 | 0,53 |
| E15 | RandomForest · F3: F2 + hava ve iç ortam (önceki gün) | 3,45 | 4,35 | 0,70 |
| E16 | RandomForest · F4: F3 + aydınlatma (önceki gün) | 3,45 | 4,34 | 0,76 |
| E18 | HistGradientBoosting · F1: geçmiş tüketim | 3,70 | 4,59 | 0,32 |
| E19 | HistGradientBoosting · F2: F1 + takvim | 3,48 | 4,21 | 0,32 |
| E20 | HistGradientBoosting · F3: F2 + hava ve iç ortam (önceki gün) | 3,85 | 4,64 | 1,34 |
| E21 | HistGradientBoosting · F4: F3 + aydınlatma (önceki gün) | 3,86 | 4,65 | 1,35 |

Testte en düşük MAE'yi RandomForest · F2: F1 + takvim verdi (3,25 kWh; seçilen modelden 0,16 kWh düşük). Seçim, geliştirme döneminde bu adayın MAE'si 3,53 kWh olduğu için yapılmadı. Bu küçük fark, 20 günlük testin belirsizlik aralığının çok içindedir (§10.2). Seçimi test sonucuna göre değiştirmek test setini model seçiminde kullanmak anlamına gelirdi.

### 10.2 Baseline'a göre iyileşme ve belirsizlik

| Karşılaştırma | ΔMAE (kWh) | %95 güven aralığı | Modelin daha iyi olduğu örneklem % |
| --- | --- | --- | --- |
| Seçilen − naive lag_7 | -0,35 | -1,66 … +1,07 | 68 |
| Seçilen − MA7 | 0,10 | -0,89 … +1,26 | 46 |
| Seçilen − naive lag_1 | -0,79 | -1,89 … +0,44 | 89 |

Eşleştirilmiş, dairesel blok bootstrap kullanıldı (blok = 7 gün, 5.000 örneklem; ardışık günlerin bağımlılığını korumak için). **İş sorusu 4:** Model, ödevdeki naive baseline'a göre MAE'yi %9,4, RMSE'yi %24,2 azalttı. Yani fayda daha çok büyük hataları azaltmada görülüyor. Ancak 20 günlük testte MAE farkı istatistiksel olarak belirsizdir (güven aralığı sıfırı içeriyor). Basit MA7 kuralına göre MAE farkı +0,10 kWh; anlamlı bir fayda yok. Geliştirme dönemindeki 61 günde de tablo benzerdi: seçilen model MA7'den %11,8, naive lag_7'den %19,8 daha düşük MAE verdi. Sonuç: makine öğrenmesi naive kurallara göre tutarlı ama mütevazı bir kazanç sağlıyor; iyi tasarlanmış bir basit kurala (MA7) göre üstünlüğü kanıtlanmış değil.

### 10.3 Actual-versus-predicted

![Şekil 11. Final test: gerçekleşen ve tahmin](figures/11_gercek_vs_tahmin_test.png)

*Şekil 11. Final test: gerçekleşen ve tahmin*  
**Bulgu:** Tahminler 13,1–15,5 kWh gibi dar bir bantta kalıyor (std 0,79); gerçekleşen değerler ise 9,3–24,3 kWh (std 4,47). Gerçek ile tahmin arasındaki korelasyon r = 0,25. Noktalar y = x çizgisine göre yatık: düşük günler fazla, yüksek günler eksik tahmin ediliyor (ortalamaya dönüş).  
**Operasyonel anlam:** Model günlük tüketim seviyesini tahmin ediyor, günlük sıçramaları yakalamıyor. Tek bir güne ait kararlarda nokta tahmin yerine aralık kullanılmalı.

### 10.4 Zaman içinde hata

![Şekil 12. Final test: zaman içinde tahmin ve hata](figures/12_zaman_icinde_hata_test.png)

*Şekil 12. Final test: zaman içinde tahmin ve hata*  
**Bulgu:** Fazla tahmin: 13 gün, eksik tahmin: 7 gün (toplam 20). En büyük üç hata, ani yükselişlerin olduğu günlerdeki eksik tahminler: 13 Mayıs (-8,9), 21 Mayıs (-8,2), 26 Mayıs (-7,7) kWh. 8 gün %80 aralığın dışında kaldı (kapsama %60). Haftalık ortalama hata +2,8 → -1,0 kWh arasında değişti.  
**Operasyonel anlam:** Hatayı sistematik bir dönem kaymasından çok, önceden kestirilemeyen tekil yüksek günler belirliyor. Ayın başında düşük günler art arda fazla tahmin edildi; bu, kayan bias izlemesinin değerini gösteriyor (§13).

### 10.5 Hata dağılımı

![Şekil 13. Hata dağılımı (test ve geliştirme)](figures/13_hata_dagilimi_test.png)

*Şekil 13. Hata dağılımı (test ve geliştirme)*  
**Bulgu:** Test hatalarının ortalaması +0,67 kWh, medyanı +1,50 kWh. Dağılım sola çarpık (çarpıklık -1,16): çoğu gün küçük fazla tahmin, birkaç gün büyük eksik tahmin. Geliştirme döneminde de (61 gün) şekil aynı: çarpıklık -1,09, ortalama -0,28, en büyük eksik tahmin -12,7 kWh. Naive lag_7 hataları her iki yöne de daha geniş yayılıyor.  
**Operasyonel anlam:** Risk asimetrik: model nadiren büyük fazla tahmin yapar, ama 8–13 kWh'lik eksik tahminler görülebilir. Kapasite ve bütçe tamponu aşağıya değil yukarıya doğru, yaklaşık +6,2 kWh bırakılmalı.

### 10.6 En büyük beş mutlak hata

| Tarih | Gün | Gerçek (kWh) | Tahmin (kWh) | Hata (kWh) | Yön | Naive tahmini | MA7 tahmini |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2016-05-13 | Cuma | 24,28 | 15,35 | -8,93 | eksik tahmin | 14,51 | 11,60 |
| 2016-05-21 | Cumartesi | 23,28 | 15,07 | -8,21 | eksik tahmin | 14,34 | 12,07 |
| 2016-05-26 | Perşembe | 21,17 | 13,44 | -7,73 | eksik tahmin | 10,08 | 13,78 |
| 2016-05-20 | Cuma | 9,32 | 14,61 | 5,29 | fazla tahmin | 24,28 | 14,21 |
| 2016-05-10 | Salı | 9,50 | 14,74 | 5,24 | fazla tahmin | 10,04 | 12,02 |

### 10.7 Yüksek ve düşük tüketimli günler

| Grup | Model | Gün | MAE (kWh) | Ortalama hata (kWh) | Eksik tahmin payı (%) |
| --- | --- | --- | --- | --- | --- |
| Düşük | Seçilen model | 7 | 4,42 | 4,42 | 0 |
| Düşük | Naive (naive_lag7) | 7 | 3,21 | 3,20 | 14 |
| Düşük | MA7 | 7 | 3,09 | 3,09 | 0 |
| Orta | Seçilen model | 10 | 1,24 | 0,74 | 40 |
| Orta | Naive (naive_lag7) | 10 | 2,30 | -0,55 | 70 |
| Orta | MA7 | 10 | 1,33 | -0,24 | 70 |
| Yüksek | Seçilen model | 3 | 8,29 | -8,29 | 100 |
| Yüksek | Naive (naive_lag7) | 3 | 9,93 | -9,93 | 100 |
| Yüksek | MA7 | 3 | 10,43 | -10,43 | 100 |

![Şekil 14. Düşük / orta / yüksek tüketimli günlerde hata](figures/14_yuksek_dusuk_gun_hatalari.png)

*Şekil 14. Düşük / orta / yüksek tüketimli günlerde hata*  
**Bulgu:** Yüksek günlerde (n=3) tüm yöntemler eksik tahmin yapıyor; seçilen modelin ortalama hatası -8,3 kWh. Orta günlerde (n=10) seçilen modelin MAE'si 1,2 kWh. Düşük günlerde (n=7) ise MAE 4,4 kWh ve hepsi fazla tahmin. Bu desen ortalamaya dönüşün iki yüzüdür.  
**Operasyonel anlam:** Model yüksek günlerde baseline'lardan daha az hata yapsa da sistematik eksik tahmin sürüyor. Yüksek tüketim riski için ek insan kontrolü şart; düşük günlerde ise fazla tahmin bütçede küçük bir ihtiyat payı yaratır.

Not: Gerçekleşen değere göre gruplamak, kusursuz olmayan her tahmincide yüksek günlerde negatif, düşük günlerde pozitif hata üretir. Bu nedenle baseline'larla karşılaştırma önemlidir. Tahmine göre gruplama (tahmin ≥ 16,4 kWh olan günler) testte 0 gün içeriyor; model yüksek tüketim öngörmedi.

### 10.8 Tahmin aralığı kapsaması

%80 aralık (tahmin -3,81 / +6,21 kWh, ortalama genişlik 10,0 kWh) için testteki kapsama oranı **%60** oldu (geliştirmede %80). Kapsama hedefin altında: test döneminde düşük günler aralığın alt sınırının altına, yüksek günler üst sınırın üstüne çıktı. Aralık yeni hatalarla düzenli olarak yeniden kalibre edilmelidir.

### 10.9 Tahmin hatası enerji planlaması için kabul edilebilir mi?

Kabul edilebilirlik kullanım amacına göre değişir. Aşağıdaki ölçütler operasyon ekibinin onayına sunulan öneri eşikleridir:

| Kullanım | Önerilen ölçüt | Sonuç | Değerlendirme |
| --- | --- | --- | --- |
| Haftalık / aylık bütçe takibi | Dönem toplamında \|hata\| ≤ %10 | 20 günlük toplamda +%4,9; tam haftalar: 2016-05-09/2016-05-15: +%8,0; 2016-05-16/2016-05-22: +%4,3 | Kabul edilebilir |
| Tipik gün planı (klima/aydınlatma programı) | MAE ≤ en iyi basit kural ve kalibre aralık | MAE 3,41 kWh (≈ %25); MA7 3,31; kapsama %60 | Sınırda: yalnızca aralıkla birlikte |
| Yoğun gün hazırlığı | Yüksek günlerin çoğunu önceden işaretleyebilmeli | Test: öngörülen yüksek gün 0 / 3; ort. hata -8,3 kWh | Kabul edilemez: insan kontrolü gerekli |

**İş sorusu 6:** Günlük ortalama 3,41 kWh mutlak hata, ortalama güç cinsinden yaklaşık 0,14 kW eder. Haftalık/aylık bütçe takibi için kabul edilebilir bir seviyedir. Tek tek günlerin planlamasında yalnızca aralıkla birlikte kullanılmalıdır; yoğun gün hazırlığı için tek başına yeterli değildir.

## 11. Hata analizi ve vaka incelemeleri

### 11.1 Dönemsel sistematik sapma

Test dönemi, haftalık:

| Hafta | Gün | Ortalama hata (kWh) | MAE (kWh) |
| --- | --- | --- | --- |
| 2016-05-02/2016-05-08 | 2 | 2,80 | 2,80 |
| 2016-05-09/2016-05-15 | 7 | 1,10 | 3,93 |
| 2016-05-16/2016-05-22 | 7 | 0,58 | 3,29 |
| 2016-05-23/2016-05-29 | 4 | -0,99 | 3,02 |

Geliştirme dönemi (örneklem-dışı), aylık:

| Ay | Gün | Ortalama hata (kWh) | MAE (kWh) |
| --- | --- | --- | --- |
| Mart | 25 | -0,66 | 3,51 |
| Nisan | 30 | -0,29 | 3,53 |
| Mayıs | 6 | 1,33 | 1,41 |

Hata otokorelasyonu (test, gecikme 1) -0,09: hatalar arka arkaya aynı yönde birikmiyor. Haftalık ortalama hatalar ayın başında fazla tahmine, sonunda hafif eksik tahmine kayıyor. Bu, kalıcı bir yanlılık değil; tüketim seviyesindeki kısa süreli dalgalanmaların izidir. Yine de kayan 14 günlük bias izlenmelidir (§13).

### 11.2 Yüksek tüketimli günlerde düşük tahmin (İş sorusu 5)

**Evet, sistematik.** Testte 3 yüksek günün tamamında eksik tahmin yapıldı (ortalama -8,3 kWh). Geliştirme döneminde de yüksek günlerde ortalama hata -7,9 kWh. Model, test döneminde hiç ≥ 16,4 kWh tahmin üretmedi (en yüksek tahmin 15,5 kWh). Nedeni iki katmanlı: (1) geçmiş tüketim yüksek günlerin habercisi değil (§6.6); (2) düzenlileştirme, belirsizlik altında tahminleri ortalamaya çekiyor. Baseline'lar da aynı günlerde eksik tahmin yapıyor, hatta daha büyük hatayla. Bu nedenle sorun modele değil, mevcut veride yüksek günlerin öncü bir işaretinin olmamasına bağlıdır.

### 11.3 Hava özellikli modellerin test davranışı (teşhis)

| Özellik | Eğitim min | Eğitim max | Test min | Test max | Test günlerinin eğitim aralığı dışındaki payı (%) |
| --- | --- | --- | --- | --- | --- |
| prev_t_out_mean | -2,94 | 15,31 | 8,56 | 19,37 | 50,00 |
| prev_t_out_max | -0,40 | 19,70 | 12,10 | 26,10 | 45,00 |
| prev_hdd | 0,00 | 20,94 | 0,00 | 9,44 | 0,00 |
| prev_t_in_out_diff | 5,73 | 22,08 | 5,04 | 15,01 | 10,00 |
| prev_lights_kwh | 0,00 | 2,18 | 0,03 | 0,95 | 0,00 |

Önceki günün ortalama dış sıcaklığı, test günlerinden 10 tanesinde (%50) eğitim döneminde görülen en yüksek değerin (15,3 °C) üzerindeydi (test max 19,4 °C). Hava özellikli Ridge'in (F3) test MAE'si 4,21 kWh, ortalama hatası +1,90 kWh oldu. Doğrusal model, eğitimde görmediği sıcaklıklara ekstrapolasyon yaptı. Bu teşhis seçimden sonra yapıldı ve hiçbir kararı değiştirmedi. Ancak hava özelliklerinin neden riskli olduğunu gösteriyor: mevsim değiştiğinde (ör. yaz soğutma dönemi) eğitim aralığı dışına çıkılır.

### 11.4 Vaka incelemeleri

| Kategori | Tarih | Gün | Tatil | Gerçek (kWh) | Tahmin (kWh) | Hata (kWh) | %80 aralık | Aralık içinde | lag_1 | lag_7 | roll7_mean | Önceki gün T_out | Önceki gün ışık (kWh) | En etkili katkılar |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| En yüksek tüketimli gün | 2016-05-13 | Cuma | - | 24,28 | 15,35 | -8,93 | 11,5–21,6 | Hayır | 10,40 | 14,51 | 11,60 | 16,5 | 0,08 | roll7_mean +1,20; roll7_max +0,54; roll3_mean +0,42 |
| En düşük tüketimli gün | 2016-05-20 | Cuma | - | 9,32 | 14,61 | 5,29 | 10,8–20,8 | Hayır | 10,08 | 24,28 | 14,21 | 12,3 | 0,03 | lag_7 +1,01; roll3_mean +0,39; lag_1 -0,28 |
| En büyük pozitif hata (fazla tahmin) | 2016-05-10 | Salı | - | 9,50 | 14,74 | 5,24 | 10,9–21,0 | Hayır | 12,25 | 10,04 | 12,02 | 18,5 | 0,95 | roll7_mean +0,99; roll7_max +0,54; roll7_std -0,41 |
| En büyük negatif hata (eksik tahmin) | 2016-05-21 | Cumartesi | - | 23,28 | 15,07 | -8,21 | 11,3–21,3 | Hayır | 9,32 | 14,34 | 12,07 | 13,8 | 0,80 | roll7_mean +0,97; roll7_max +0,51; roll3_mean +0,40 |

*En etkili katkılar*: medyan referansına göre tek değişkenli katkıdır, yani tahmin(x) − tahmin(x, özellik = eğitim medyanı) (kWh). Doğrusal modelde bu katkılar tamdır ve toplanabilir.

- **En yüksek tüketimli gün — 13 Mayıs 2016 (Cuma):** gerçek 24,3 kWh, tahmin 15,4 kWh, hata -8,9 kWh (aralık 11,5–21,6; dışında). Eğitim dönemindeki tipik Cuma 13,5 kWh; o gün tüketim bunun 1,79 katı. Gün içinde ortalama gücün ≥ 2 kW olduğu 15 adet 10 dakikalık aralık var (ilki 06:30, sonuncusu 18:10); bu aralıkların günlük enerjideki payı %31. Önceki gün 10,4 kWh, son 7 günün ortalaması 11,6 kWh; modelin en etkili katkıları: roll7_mean +1,20; roll7_max +0,54; roll3_mean +0,42.
- **En düşük tüketimli gün — 20 Mayıs 2016 (Cuma):** gerçek 9,3 kWh, tahmin 14,6 kWh, hata +5,3 kWh (aralık 10,8–20,8; dışında). Eğitim dönemindeki tipik Cuma 13,5 kWh; o gün tüketim bunun 0,69 katı. Gün içinde ortalama gücün ≥ 2 kW olduğu hiçbir 10 dakikalık aralık yok. Önceki gün 10,1 kWh, son 7 günün ortalaması 14,2 kWh; modelin en etkili katkıları: lag_7 +1,01; roll3_mean +0,39; lag_1 -0,28.
- **En büyük pozitif hata (fazla tahmin) — 10 Mayıs 2016 (Salı):** gerçek 9,5 kWh, tahmin 14,7 kWh, hata +5,2 kWh (aralık 10,9–21,0; dışında). Eğitim dönemindeki tipik Salı 13,4 kWh; o gün tüketim bunun 0,71 katı. Gün içinde ortalama gücün ≥ 2 kW olduğu 1 adet 10 dakikalık aralık var (17:50); bu aralığın günlük enerjideki payı %4. Önceki gün 12,2 kWh, son 7 günün ortalaması 12,0 kWh; modelin en etkili katkıları: roll7_mean +0,99; roll7_max +0,54; roll7_std -0,41. İlk sıradaki gün (2016-05-20) başka kategoride incelendi; sıradaki gün alındı.
- **En büyük negatif hata (eksik tahmin) — 21 Mayıs 2016 (Cumartesi):** gerçek 23,3 kWh, tahmin 15,1 kWh, hata -8,2 kWh (aralık 11,3–21,3; dışında). Eğitim dönemindeki tipik Cumartesi 13,9 kWh; o gün tüketim bunun 1,68 katı. Gün içinde ortalama gücün ≥ 2 kW olduğu 20 adet 10 dakikalık aralık var (ilki 09:30, sonuncusu 23:20); bu aralıkların günlük enerjideki payı %43. Önceki gün 9,3 kWh, son 7 günün ortalaması 12,1 kWh; modelin en etkili katkıları: roll7_mean +0,97; roll7_max +0,51; roll3_mean +0,40. İlk sıradaki gün (2016-05-13) başka kategoride incelendi; sıradaki gün alındı.

![Şekil 15. Vaka günlerinin gün içi profili ve tipik profil](figures/16_vaka_gunleri_profil.png)

*Şekil 15. Vaka günlerinin gün içi profili ve tipik profil*  
**Bulgu:** Yüksek ve eksik tahmin edilen günler, gün boyunca tekrarlanan 2–5 kW'lık yüksek güç bloklarıyla oluşuyor. Düşük ve fazla tahmin edilen günlerde ise profil taban yükün hemen üzerinde seyrediyor ve tipik akşam tepesi bile zayıf. Veri cihaz bazında ayrıştırılmadığı için blokların hangi cihazdan geldiği bilinmiyor.  
**Operasyonel anlam:** Hatanın kaynağı, önceki günlerin verisinde izi olmayan gün içi yüksek güç olaylarıdır. Bu olayların planlı olanları (bakım, temizlik, etkinlik) takvime işlenirse insan incelemesi bu boşluğu kapatabilir. Gün içi kümülatif tüketim izlemesi de erken uyarı sağlar.

### 11.5 Yayın kapısının test dönemine uygulanması

Yayın kapısı test günlerine geriye dönük uygulandı: YAYINLA: 20 gün. Yüksek tüketim işareti (tahmin ≥ 16,4 kWh) 0 gün. Veri temiz olduğu için kapı test döneminde hiçbir tahmini durdurmadı. Kapının bozuk veride tahmini durdurduğu, sentetik testlerle ayrıca doğrulandı: önceki günden ölçüm silindiğinde ve negatif sayaç değeri eklendiğinde sonuç YAYINLAMA oldu (`reports/validation_results.md`, V15).

## 12. Özellik etkisi ve model yorumu

### 12.1 Küresel özellik etkisi

![Şekil 16. Permutation importance ve standartlaştırılmış Ridge katsayıları](figures/15_ozellik_etkisi.png)

*Şekil 16. Permutation importance ve standartlaştırılmış Ridge katsayıları*  
**Bulgu:** Permutation importance'a göre en etkili özellikler roll7_mean (0,097 kWh MAE artışı) ve lag_1 (0,082 kWh). Diğerlerinin etkisi ≤ 0,037 kWh ve belirsizlik çubukları sıfırı kapsıyor. Ridge katsayılarında roll7_mean -0,70, lag_7 +0,42, lag_1 +0,39, roll3_mean -0,28 (kWh / 1 standart sapma).  
**Operasyonel anlam:** Model temel olarak 'son haftanın düzeyi' ile 'dün ve geçen haftanın aynı günü' bilgisini dengeleyerek çalışıyor; tek bir özelliğe aşırı bağımlı değil. Etkiler küçük olduğu için çıktı ortalamaya yakın kalıyor. Bu da hem düşük varyanslı, hem de yüksek günleri kaçıran davranışı açıklıyor.

### 12.2 İlişkilerin yönü

- **roll7_mean (-0,70 kWh/std):** Bu veri ve model kapsamında, son 7 günün ortalaması yüksek olduğunda model ertesi gün için daha düşük tahmin üretiyor (diğer özellikler sabitken). Bu, otokorelasyonda 2–6 gün gecikmelerdeki hafif negatif ilişkiyle tutarlı bir ortalamaya dönüş / telafi örüntüsüdür.
- **lag_1 (+0,39) ve lag_7 (+0,42):** Dünkü tüketim ve geçen haftanın aynı günü, diğerleri sabitken, daha yüksek tahminle ilişkili. lag_7'nin ağırlığı, verideki zayıf haftalık döngüyü yansıtıyor.
- Standart sapma ve maksimum özellikleri birbirini kısmen dengeleyen küçük katkılar veriyor; tek başına yorumlanmamalı (özellikler birbiriyle ilişkili).

### 12.3 Yorum sınırları

Bu açıklamalar ilişkinin yönünü gösterir; **nedensellik kanıtı değildir**. Örneğin "son haftanın yüksek olması ertesi günü düşürür" denemez. Doğru ifade şudur: "bu veri ve model kapsamında, son 7 günün ortalaması yüksek olduğunda model daha düşük tahmin üretmektedir". Katsayılar ilişkili özellikler arasında paylaşıldığından tek tek büyüklükleri kararsızdır. Permutation importance da ilişkili özelliklerde etkiyi bölüştürür. Sıcaklık, nem ve aydınlatma için de yalnızca "bu veri kapsamında tahmin doğruluğuna katkı sağlamadı" denebilir; tüketim üzerindeki gerçek etkileri hakkında hüküm verilemez.

## 13. Operasyonel öneri ve sınırlılıklar

### 13.1 Tesis yöneticisi için bir sayfalık sonuç

**Ertesi gün tahmini nasıl okunur?** Her gece D günü kapandıktan sonra (≈ 00:05) D+1 için üç bilgi yayınlanır: (1) **nokta tahmin**, ör. 13,7 kWh (≈ 0,57 kW ortalama güç); (2) **%80 aralık**, tahmin -3,8 / +6,2 kWh; (3) **yayın durumu**. Aralık asimetriktir, çünkü yüksek tüketim sürprizleri düşük olanlardan büyüktür.

**Beklenen hata (kWh):** Tipik günlük mutlak hata ≈ 3,4 kWh (≈ %25, ≈ 0,14 kW ortalama güç). Günlerin yarısında hata ≤ 2,9 kWh. Dönem toplamında hata çok daha küçüktür (20 günde +%4,9). Haftalık ve aylık bütçe takibinde güvenle, tek gün kararlarında temkinle kullanın.

**Yüksek tüketim beklenen günlerde ek kontrol:** 'Yüksek tüketim beklenen gün' şöyle tanımlanır: tahmin ≥ 16,4 kWh **veya** takvimde yoğun etkinlik, bakım ya da temizlik planı **veya** son 7 günde ≥ 2 yüksek gün. Model yüksek günleri çoğunlukla öngöremediği için takvim bilgisi esastır. Bu günlerde yönetici: (a) yüksek güçlü yüklerin aynı saatlere yığılıp yığılmadığını plan üzerinden kontrol eder; (b) 12:00 ve 17:00'de kümülatif tüketimi tipik profille (Şekil 6) karşılaştırır; (c) önceki günün sensör ve sayaç verisini kontrol ederek ani artışın veri hatası olmadığını teyit eder; (d) sonucu izleme kaydına işler. Bu kontroller insan tarafından yapılır.

**Tahmin hangi veri kalitesi koşullarında yayınlanmaz (YAYINLAMA)?** Önceki günün ölçüm kapsaması < %95; son 7 günde kapsaması yetersiz bir gün var (gecikme özellikleri güvenilmez); model girdilerinde eksik değer var; önceki gün sayaç değerleri fiziksel sınırların dışında (< 0 veya > 1.500 Wh / 10 dk) ya da eksik. Tahmin eğitim aralığı dışındaysa veya dünkü tüketim olağandışıysa durum **İNSAN İNCELEMESİ** olur.

**Yeniden değerlendirme sıklığı:** Haftalık olarak kayan 14 günlük MAE, bias ve aralık kapsaması izlenir. Aylık olarak model genişleyen pencereyle yeniden eğitilir ve son 8 haftalık örneklem-dışı performansla (bu rapordaki kuralla) yeniden seçilir; aralık son hatalarla yeniden kalibre edilir. Şu durumlarda hemen yeniden değerlendirilir: kayan 14 günlük MAE > 5,0 kWh (geliştirme MAE'sinin 1,5 katı), 4 haftalık aralık kapsaması < %65, mevsim geçişi (ör. soğutma dönemi), bina kullanımında veya cihaz envanterinde değişiklik, yeni sayaç ya da sensör.

**Sınır:** Bu sistemde otomatik ekipman kontrolü yoktur. Sistem ekipmanı açıp kapatmaz, set değeri değiştirmez ve otomatik mali karar önerisi (tarife, alım, bütçe aktarımı) üretmez. Çıktı yalnızca tesis yöneticisinin hazırlık yapmasını destekleyen analitik bir tahmin raporudur; nihai karar insana aittir.

### 13.2 Model hangi koşullarda kullanılmamalı veya insan tarafından ayrıca incelenmeli? (İş sorusu 7)

- Yayın kapısı YAYINLAMA veya İNSAN İNCELEMESİ dediğinde.
- Eğitimde görülmemiş takvim koşullarında: resmî tatiller (eğitimde yalnızca Paskalya var), uzun izinler, özel etkinlikler.
- Eğitim dönemi dışındaki iklim koşullarında (eğitim Ocak–Nisan ortası; testte 10 günde önceki günün sıcaklığı eğitim aralığının dışındaydı): yaz soğutma dönemi gelmeden yeniden eğitim gerekir.
- Yoğun gün hazırlığında tek kaynak olarak: model yüksek günleri sistematik olarak eksik tahmin ediyor.
- Bina kullanımı, doluluk düzeni veya cihaz envanteri değiştiğinde; yeni sayaç/sensör devreye girdiğinde.
- Kayan performans alarmı (MAE, bias, kapsama) açıkken.
- Farklı bir binada (ör. gerçek bir ofiste) o binanın verisiyle yeniden eğitilip doğrulanmadan.

### 13.3 Sınırlılıklar

- **Bina türü:** Veri bir konuttan geliyor; ofis davranışını (mesai, hafta sonu boşluğu, HVAC programı) temsil etmiyor.
- **Kısa dönem:** 136 gün, tek bir kış–ilkbahar dönemi; mevsimsellik ve tatil etkileri öğrenilemiyor.
- **Küçük test seti:** 20 gün; metriklerin belirsizliği yüksek (§10.2).
- **Hava verisi:** Saatlik istasyon verisinin enterpolasyonu; bina konumundaki mikroklimayı yansıtmayabilir.
- **Doluluk / cihaz bilgisi yok:** Yüksek günlerin nedeni (hangi cihaz, kaç kişi) veride yok.
- **Zaman dilimi:** Zaman damgalarında yaz saati uygulanmamış görünüyor; saat bazlı yorumlarda ±1 saat belirsizlik var.
- **Sensör kalitesi:** RH_6 sensörü şüpheli; canlı sistemde otomatik sensör sağlığı kontrolü gerekir.

## 14. Sonuç ve sonraki adımlar

### 14.1 Sonuç: iş sorularına cevaplar

| # | İş sorusu | Cevap | Kanıt |
| --- | --- | --- | --- |
| 1 | Tüketim hangi dönemlerde ve koşullarda yükseliyor? | Mevsimsel trend yok (aylık 13,4–14,5 kWh). Yükselişler tekil günlerde; en yüksek ortalamalar Pazartesi, Cumartesi ve Cuma. Gün içinde 17–20 akşam tepesi var. Yüksek günler gün boyu tekrarlanan 2–5 kW bloklarıyla oluşuyor. Dış sıcaklıkla ilişki yok; aydınlatmayla aynı gün pozitif ilişki var. | §6, Şekil 3–8, 15 |
| 2 | Geçmiş gün tüketimi ne kadar güçlü bir sinyal? | Zayıf: r(t, t−1) = 0,10, R² = %1,0. Naive lag_1 en kötü yöntem (gel. MAE 4,57). Geçmişin özetleri düzenlileştirilmiş modelde birlikte kullanılınca MAE naive lag_7'ye göre %20 düşüyor (gel.). | §6.6, §9 |
| 3 | Hava ve aydınlatma doğruluğu artırıyor mu? | Hayır. Ridge gel. MAE: F1 3,32 → F3 3,48 → F4 3,50 kWh. Hedef günün gerçek havası bile (senaryo) 3,43. Testte hava özellikli modeller ekstrapolasyon nedeniyle daha da kötüleşti. | §9.5, §11.3 |
| 4 | ML, basit operasyonel baseline'a göre anlamlı fayda sağlıyor mu? | Kısmen. Naive lag_7'ye göre test MAE %9,4, RMSE %24,2 daha iyi, ancak 20 günde istatistiksel olarak belirsiz (GA -1,66 … +1,07). MA7 kuralına göre fark yok (+0,10 kWh). | §10.2 |
| 5 | Yüksek günlerde sistematik düşük tahmin var mı? | Evet: testte 3/3 yüksek gün eksik tahmin edildi (ort. -8,3 kWh); geliştirmede ort. -7,9 kWh. Model test döneminde hiç ≥ 16,4 kWh tahmin üretmedi. | §10.7, §11.2 |
| 6 | Hata planlama için kabul edilebilir mi? | Haftalık/aylık bütçe için evet (20 günlük toplamda +%4,9). Tipik gün için sınırda (MAE 3,4 kWh ≈ %25). Yoğun gün hazırlığı için hayır. | §10.9 |
| 7 | Hangi koşullarda kullanılmamalı / insan incelemeli? | Yayın kapısı başarısızsa; eğitimde görülmemiş iklim veya takvim koşullarında; yoğun gün beklentisinde; bina kullanımı değiştiğinde; performans alarmında; başka bir binada yeniden eğitilmeden. | §13.2 |

Genel sonuç: Günlük cihaz tüketimi bu veride büyük ölçüde günden güne değişen kullanım olaylarıyla belirleniyor. Seçilen Ridge modeli, yalnızca sayaç verisiyle, naive kurallardan tutarlı biçimde daha düşük hata veriyor ve sade, açıklanabilir, dayanıklı bir yapıya sahip. Ancak yüksek günleri öngöremiyor ve basit bir 7 günlük ortalama kuralından anlamlı biçimde iyi değil. Doğru kullanım, bu tahmini bütçe ve tipik gün planlamasında bir referans olarak kullanmak ve yoğun günleri insan kontrolü ve takvim bilgisiyle yönetmektir.

### 14.2 Sonraki adımlar

1. **Gerçek ofis verisi:** BMS/HVAC programı, kartlı giriş veya doluluk sayımı ve mesai takvimiyle yeniden eğitim.
2. **Daha uzun geçmiş:** En az bir tam yıl; mevsim ve tatil etkilerinin öğrenilmesi.
3. **Gün içi erken uyarı (nowcasting):** 12:00 ve 17:00'deki kümülatif tüketimle güncellenen gün sonu tahmini.
4. **Olay/takvim entegrasyonu:** Bakım, temizlik ve etkinlik takvimini yüksek gün işareti olarak kullanmak.
5. **Aralık kalibrasyonu:** Kayan pencereli konformal yöntem; alt tarafın genişletilmesi.
6. **Hava tahmini:** Ancak ölçülmüş bir fayda gösterirse eklenmeli (bu veride yok); soğutma döneminde yeniden test edilmeli.
7. **İzleme ve yeniden eğitim:** §13.1'deki haftalık izleme ve aylık yeniden eğitim döngüsünün otomasyonu (insan onaylı).

### 14.3 Yeniden üretim: çalıştırma talimatı ve paket sürümleri

**Tek komut** (proje klasöründe, VS Code terminalinde):

```bash
python run_all.py
```

Bu komut `.venv` sanal ortamını oluşturur (yoksa), `requirements.txt` paketlerini kurar, pipeline'ı çalıştırır (veri → özellik → eğitim/seçim → tek seferlik test → görseller → bu rapor), notebook'u çalıştırıp çıktılarını kaydeder ve `src/validate.py` doğrulamalarını yürütür. macOS/Linux'ta `python` yoksa `python3 run_all.py` kullanın. Elle adımlar: `python -m venv .venv` → ortamı etkinleştir → `pip install -r requirements.txt` → `python -m src.pipeline` → `python -m src.validate`. Notebook: `notebooks/01_eda_and_modeling.ipynb` dosyasını açın, çekirdek olarak `.venv` ortamını seçin ve *Run All* deyin.

**Paket sürümleri** (bu raporu üreten çalıştırma):

| Bileşen | Sürüm |
| --- | --- |
| python | 3.13.18 |
| platform | Linux-6.18.44-fc-v2836-x86_64-with-glibc2.39 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.10.0 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| holidays | 0.111 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| ipykernel | 7.4.0 |

Rastgelelik sabitlendi (`random_state = 42`). Aynı paket sürümleriyle sonuçlar birebir tekrarlanır. Sabit sürümler `requirements-lock.txt` dosyasındadır.

### 14.4 Son değerlendirme sorusu: agent sistemine geçiş planı

**Agent'ın üstleneceği görevler:** Her gece yeni 10 dakikalık veriyi okuyup veri sözleşmesini ve kalite kontrollerini çalıştırmak; yayın kapısını uygulayıp ertesi gün tahmini, aralığı ve gerekçesini üretmek; günlük toplam, gün içi yük blokları ve sensör tutarlılığı için anomali tespiti; haftalık performans ve sapma raporu; tesis yöneticisine kanıt bağlantılı öneri taslakları hazırlamak.

**İnsan onayında kalanlar:** Ekipman programı ve set değeri değişiklikleri, bütçe ve diğer mali kararlar, yeni model sürümünün üretime alınması, eşik ve yayın kuralı değişiklikleri, veri dışlama/düzeltme kararları. Agent'ın ekipmana yazma yetkisi yoktur.

**Veri kaynakları ve araçlar:** Sayaç ve BMS/IoT sensör akışı (salt okuma), takvim/etkinlik ve bakım kayıtları; hava tahmini yalnızca ölçülmüş fayda gösterirse. Araç olarak zaman serisi veritabanı, zamanlanmış görevler, model kayıt defteri (sürüm + veri özeti), onay/bilet sistemi ve izleme panosu kullanılır.

**Modelin rolü:** Karar verici değil, kanıt üreten bir bileşendir: nokta tahmin, aralık ve özellik katkıları üretir. Agent bunları kurallar ve takvimle birleştirir; model çıktısı tek başına öneri gerekçesi sayılmaz.

**İzleme:** Günlük olarak kapsama, sınır dışı değerler ve sensör tutarlılığı (ör. RH_6 ile RH_out, çiy noktası ≤ sıcaklık) izlenir. Haftalık olarak kayan 14 günlük MAE, bias, aralık kapsaması ve yüksek gün hatası izlenir; MAE geliştirme değerinin 1,5 katını aşarsa veya kapsama %65'in altına düşerse alarm ve insan incelemesi başlar. Aylık olarak yeni model adayı ve baseline'lar gölge modda karşılaştırılır.

**Yanlış önerilere karşı güvenlik:** Her öneri kanıt bağlantısı ve güven düzeyi taşır. Öneri türleri beyaz listeyle sınırlıdır; yüksek etkili öneriler iki kişilik onay gerektirir. Tüm öneriler ve onaylar denetim kaydına yazılır, hatalı öneri oranı izlenir ve bir acil durdurma anahtarı bulunur.

**Öneri üretmemesi gereken durumlar:** Yayın kapısı YAYINLAMA dediğinde; tahmin eğitim aralığı dışında olduğunda; drift alarmı açıkken; eğitimde görülmemiş takvim/iklim koşullarında; doğrulanmamış bir model sürümüyle; veri kaynağına ulaşılamadığında.

**Prototipten üretime aşamalar:** (0) Bu rapordaki çevrimdışı pipeline. (1) Gölge mod (4–8 hafta): öneriler yalnızca kaydedilir ve insan kararlarıyla karşılaştırılır. (2) Danışman mod: öneriler yöneticiye gider, her biri onay/ret ile etiketlenir. (3) Sınırlı üretim: hizmet seviyesi hedefleri, izleme panosu ve aylık model gözden geçirmesi; kritik aksiyonlar her zaman insan onaylıdır. Her geçiş ölçülmüş bir ölçüte bağlıdır (ör. ardışık 4 hafta MAE ≤ baseline, kapsama ≥ %75, hatalı öneri oranı < %10).

