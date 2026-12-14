# CLAUDE.md — HandCtrl: Ten Rengi Segmentasyonu ile Gerçek Zamanlı El Hareketi Kontrolü

Bu dosya, bu depoda çalışan Claude Code için proje rehberidir. Her oturumun başında oku; bir aşamayı bitirdiğinde en alttaki **İlerleme** bölümünü güncelle.

## 1. Proje özeti

Trakya Üniversitesi **Sayısal Görüntü İşleme** dersi dönem projesi. Web kamerasından alınan görüntüde eli **klasik görüntü işleme yöntemleriyle** (ten rengi segmentasyonu, morfoloji, kontur analizi, dışbükey örtü ve dışbükeylik kusurları) bulur, parmak sayısını ve el hareketini tanır, bunları fare ve klavye komutlarına çevirir.

**Asıl hedef çalışan bir demo değil, dersin konularını gösteren, adımları görselleştirilebilen ve ölçülebilen bir boru hattıdır (pipeline).** Kodla ilgili her karar bu hedefe göre verilmeli.

### Kesin kurallar

- **Klasik boru hattında derin öğrenme yok.** Tek istisna `src/handctrl/landmarks.py`: kullanıcının isteğiyle (2026-12-14) eklenen, MediaPipe tabanlı ayrı **landmark modu** (`tracker: landmark`, uygulamanın varsayılanı). Klasik hat (`--tracker classic`) bu modülü kullanmaz; rapor ve `evaluate.py` klasik hattı ölçer.
- **Her işlem adımı ara çıktı üretebilmeli.** Her modül, maskeyi/görüntüyü döndürür; `--debug` modunda tüm ara adımlar ayrı pencerelerde ya da tek mozaik pencerede gösterilir; `--save-steps` ile `docs/figures/` altına PNG olarak kaydedilir (rapor için).
- **"Elle yazılmış" sürümler:** Aşağıdaki işlemlerin hem OpenCV hem de kendi NumPy implementasyonu `src/handctrl/manual/` içinde bulunur ve testlerde birbiriyle karşılaştırılır: RGB→YCrCb dönüşümü, ikili erozyon/genişleme, açma/kapama, bağlı bileşen etiketleme, histogram hesaplama. Çalışma zamanında hız için OpenCV sürümü kullanılır; config ile manuel sürüme geçilebilir.
- **Güvenlik:** Fare/klavye kontrolü varsayılan olarak **kapalıdır** (`dry_run: true`). Kontrol bir kısayol tuşuyla (varsayılan `c`) açılıp kapanır. `pyautogui.FAILSAFE = True` asla kapatılmaz.
- Yeni bir bağımlılık eklemeden önce kullanıcıya sor.

## 2. Teknoloji

- Python 3.10+
- `opencv-contrib-python<5`, `numpy`: görüntü işleme (`opencv-python` ile birlikte kurma, cv2 çakışır)
- `mediapipe`: yalnızca landmark modu; model `models/hand_landmarker.task` (git dışı, bkz. README)
- `pyautogui`: fare/klavye kontrolü (Windows/macOS/Linux)
- `pyyaml`: yapılandırma
- `pytest`, `ruff`: test ve lint
- `matplotlib`: yalnızca değerlendirme grafikleri için (`scripts/`, `experiments/`)

Hedef performans: 640×480 çözünürlükte **≥ 25 FPS**, kare başına işlem süresi **< 30 ms** (sıradan bir dizüstü bilgisayarda).

## 3. Komutlar

```bash
# Kurulum (Windows)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Kurulum (macOS/Linux)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Çalıştırma
python -m handctrl                      # normal mod (kontrol kapalı başlar)
python -m handctrl --debug              # ara adımları göster
python -m handctrl --calibrate          # ten rengi kalibrasyonu
python -m handctrl --video data/raw/ornek.mp4 --debug   # kayıtlı videoda çalıştır
python -m handctrl --save-steps         # ara adımları docs/figures/ altına kaydet

# Test ve lint
pytest -q
ruff check src tests
ruff format src tests

# Değerlendirme
python scripts/record_dataset.py        # etiketli test videosu kaydet
python scripts/evaluate.py              # doğruluk, karışıklık matrisi, FPS raporu
```

## 4. Mimari

```
handctrl/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── pyproject.toml
├── config/
│   └── default.yaml          # tüm eşikler, çekirdek boyutları, hareket eşlemeleri
├── src/handctrl/
│   ├── __main__.py           # CLI giriş noktası (argparse)
│   ├── app.py                # ana döngü: capture → pipeline → gesture → controller → UI
│   ├── config.py             # dataclass tabanlı config, YAML yükleme
│   ├── capture.py            # kamera/video kaynağı, FPS ölçümü, ayna çevirme
│   ├── preprocess.py         # yeniden boyutlandırma, Gauss/medyan bulanıklaştırma, ROI
│   ├── segmentation.py       # ten rengi maskesi: YCrCb eşik, HSV eşik, histogram geri izdüşümü
│   ├── calibration.py        # kullanıcının elinden örnek alıp eşik/histogram öğrenme
│   ├── background.py         # arka plan çıkarma (MOG2 veya ortalama arka plan), yüz maskeleme (Haar)
│   ├── morphology.py         # açma, kapama, delik doldurma, en büyük bileşeni seçme
│   ├── contour.py            # el konturu, dışbükey örtü, dışbükeylik kusurları, ağırlık merkezi
│   ├── features.py           # parmak sayısı, parmak ucu, alan/örtü oranı, yönelim
│   ├── gestures.py           # kural tabanlı sınıflandırıcı + zamansal filtre (durum makinesi)
│   ├── tracking.py           # imleç yumuşatma (EMA / Kalman), aktif bölge → ekran eşlemesi
│   ├── landmarks.py          # landmark modu: MediaPipe eklem noktaları → hareket (klasik hattın dışında)
│   ├── controller.py         # pyautogui eylemleri, dry-run, tıklama debounce
│   ├── visualize.py          # çizimler, mozaik debug görünümü, adım kaydetme
│   ├── types.py              # FrameResult, HandFeatures, Gesture vb. dataclass'lar
│   └── manual/               # derste anlatılan algoritmaların NumPy implementasyonları
│       ├── color.py
│       ├── morphology.py
│       ├── components.py
│       └── histogram.py
├── tests/
│   ├── conftest.py           # sentetik el maskesi üreten fixture'lar
│   ├── data/                 # birkaç küçük örnek kare (PNG)
│   ├── test_segmentation.py
│   ├── test_morphology.py
│   ├── test_contour.py
│   ├── test_gestures.py
│   └── test_manual_vs_opencv.py
├── scripts/
│   ├── record_dataset.py
│   └── evaluate.py
├── experiments/
│   ├── compare_color_spaces.py   # YCrCb vs HSV vs geri izdüşüm
│   └── baseline_mediapipe.py     # isteğe bağlı, yalnızca karşılaştırma
├── data/
│   ├── raw/                  # kayıtlı videolar (git'e eklenmez)
│   └── labels/               # kare → hareket etiketleri (CSV)
└── docs/
    ├── figures/              # --save-steps çıktıları
    └── rapor.md              # proje raporu taslağı
```

### Veri akışı

```
Kare (BGR)
 → preprocess      : ayna çevir, yeniden boyutlandır, Gauss bulanıklaştır, aktif ROI kırp
 → segmentation    : ten maskesi (YCrCb eşik VEYA kalibre edilmiş histogram geri izdüşümü)
 → background      : (isteğe bağlı) hareket maskesi ile AND, yüz bölgesini sil
 → morphology      : açma (gürültü) → kapama (delikler) → en büyük bağlı bileşen
 → contour         : en büyük kontur, approxPolyDP, convexHull, convexityDefects, momentler
 → features        : parmak sayısı, parmak ucu konumu, solidity, ağırlık merkezi
 → gestures        : ham etiket → N karelik çoğunluk oylaması → durum makinesi olayları
 → tracking        : parmak ucu → yumuşatılmış ekran koordinatı
 → controller      : move / click / drag / scroll / right_click (dry_run değilse)
 → visualize       : overlay + debug mozaik
```

### Tasarım ilkeleri

- **Saf fonksiyonlar:** `segmentation`, `morphology`, `contour`, `features` modülleri durumsuzdur: girdi `np.ndarray`, çıktı `np.ndarray` ya da dataclass. Durum yalnızca `gestures`, `tracking`, `background` ve `controller` içinde tutulur.
- **Sihirli sayı yok:** Tüm eşikler ve çekirdek boyutları `config/default.yaml` dosyasından gelir.
- Her modül, ara görüntüleri `dict[str, np.ndarray]` olarak döndüren bir `debug` çıktısı verebilir; `visualize.py` bunları birleştirir.
- Görüntü koordinat düzeni her yerde `(x, y)`; NumPy indekslemesinde `[y, x]` olduğunu unutma.
- Tip ipuçları zorunlu; public fonksiyonlarda kısa Türkçe docstring (algoritmanın hangi ders konusuna karşılık geldiğini belirt).

## 5. Algoritma notları

### Ten rengi segmentasyonu
- Varsayılan: YCrCb uzayında `Cr ∈ [133, 173]`, `Cb ∈ [77, 127]` (literatürdeki klasik aralık; Y kanalı aydınlatmaya duyarlı olduğu için kullanılmaz).
- Alternatif: HSV eşikleme (karşılaştırma için).
- Kalibrasyon: kullanıcı elini ekrandaki kutulara koyar, Cr-Cb 2B histogramı çıkarılır, normalize edilir; çalışma anında `cv2.calcBackProject` ile olasılık haritası üretilir ve eşiklenir.

### Gürültü ve morfoloji
- Medyan bulanıklaştırma (5×5) → açma (elips çekirdek, 3–5 px) → kapama (7–9 px) → en büyük bağlı bileşen → delik doldurma (flood fill).
- Alanı `min_hand_area` değerinden küçük bileşen "el yok" sayılır.

### Kontur analizi ve parmak sayma
- `convexityDefects` ile kusur noktaları bulunur. Bir kusur, aşağıdakileri sağlıyorsa parmak arası sayılır:
  - derinlik > `defect_min_depth` (el boyutuna oranlı, ör. sınırlayıcı kutu yüksekliğinin %10'u),
  - başlangıç–kusur–bitiş açısı < 90° (kosinüs teoremi),
  - kusur noktası ağırlık merkezinin altında değil (bilek kusurlarını elemek için).
- Parmak sayısı = geçerli kusur sayısı + 1. Sıfır kusurda tek parmak ile yumruğu ayırmak için `solidity = alan / örtü alanı` ve en uzak örtü noktasının merkeze uzaklığı kullanılır.
- Parmak ucu: ağırlık merkezinin üstünde kalan, merkeze en uzak örtü noktası.

### Hareket seti (varsayılan eşleme, config'ten değiştirilebilir)

| Hareket | Tanım | Eylem |
|---|---|---|
| `POINT` | 1 parmak | imleci taşı |
| `FIST` | 0 parmak, solidity yüksek | sol tık (FIST'e geçişte), basılı tutulursa sürükle |
| `TWO` | 2 parmak | dikey kaydırma (parmak ucunun y hareketi) |
| `THREE` | 3 parmak | sağ tık |
| `PALM` | 5 parmak | duraklat / boşta |
| `NONE` | el yok veya belirsiz | hiçbir şey |

### Zamansal kararlılık
- Son `N = 5` karede çoğunluk oylaması; bir hareketin "aktif" sayılması için en az `k = 4` kare.
- Tıklama yalnızca durum **geçişinde** tetiklenir; tıklamadan sonra `click_cooldown_ms` (varsayılan 400 ms) bekleme süresi uygulanır.
- İmleç: kamera görüntüsünün ortasındaki aktif dikdörtgen ekrana doğrusal eşlenir; EMA (`alpha = 0.3`) ile yumuşatılır; 3 piksellik ölü bölge titremeyi keser.

## 6. Aşamalar

Aşamalar sırayla yapılır. **Bir aşama, kabul kriterleri sağlanmadan ve testleri geçmeden bitmiş sayılmaz.** Her aşamanın sonunda kısa bir özet yaz ve kullanıcıya demo komutunu söyle.

### Aşama 0 — İskelet
- Klasör yapısı, `pyproject.toml`, `requirements.txt`, `config/default.yaml`, `config.py`, `types.py`, `.gitignore` (`data/raw/`, `.venv/`).
- **Kabul:** `pytest` (boş) ve `ruff check` hatasız çalışır; `python -m handctrl --help` çıktı verir.

### Aşama 1 — Görüntü yakalama
- `capture.py`: kamera veya video dosyası, ayna çevirme, FPS sayacı; `app.py` içinde basit döngü; `q` ile çıkış.
- **Kabul:** Kamera görüntüsü FPS bilgisiyle gösterilir; `--video` ile dosya oynatılır.

### Aşama 2 — Sabit eşikli ten segmentasyonu
- `preprocess.py`, `segmentation.py` (YCrCb + HSV), `--debug` mozaiği (orijinal | maske).
- `manual/color.py`: BGR→YCrCb NumPy implementasyonu ve OpenCV ile karşılaştırma testi.
- **Kabul:** Düz arka planda el maskesi belirgin; manuel dönüşüm OpenCV'den en fazla ±1 farklı.

### Aşama 3 — Morfoloji ve el bölgesi
- `morphology.py`; `manual/morphology.py` ve `manual/components.py` + karşılaştırma testleri.
- **Kabul:** Maske, tek ve deliksiz bir el bölgesine indirgenir; sentetik gürültülü maskelerde testler geçer.

### Aşama 4 — Kontur, örtü ve parmak sayma
- `contour.py`, `features.py`; overlay: kontur (yeşil), örtü (mavi), kusurlar (kırmızı), parmak ucu (sarı).
- Testler: sentetik "el" şekilleri (avuç dairesi + n adet dikdörtgen parmak) ile 0–5 parmak doğru sayılmalı.
- **Kabul:** Sentetik testlerde %100, canlı kamerada gözle tutarlı sayım.

### Aşama 5 — Kalibrasyon ve dayanıklılık
- `calibration.py` (histogram geri izdüşümü), `background.py` (MOG2 + Haar ile yüz maskeleme).
- `experiments/compare_color_spaces.py`: aynı karelerde YCrCb, HSV ve geri izdüşüm maskelerini yan yana kaydeder.
- **Kabul:** Farklı ışık koşullarında kalibrasyon sonrası maske kalitesi gözle iyileşir; yüz, el olarak seçilmez.

### Aşama 6 — Hareket sınıflandırma
- `gestures.py`: kural tabanlı sınıflandırıcı + çoğunluk oylaması + durum makinesi (olaylar: `GESTURE_START`, `GESTURE_HOLD`, `GESTURE_END`).
- **Kabul:** Ekranda kararlı hareket etiketi; hızlı el değişimlerinde titreme yok; durum makinesi birim testleri geçer.

### Aşama 7 — Bilgisayar kontrolü
- `tracking.py`, `controller.py`; `dry_run` modunda eylemler yalnızca konsola yazılır.
- **Kabul:** Kontrol `c` ile açılınca imleç akıcı hareket eder; tık, sürükleme, kaydırma ve sağ tık çalışır; FAILSAFE aktiftir.

### Aşama 8 — Değerlendirme
- `scripts/record_dataset.py`: her hareket için etiketli kısa videolar kaydeder (`data/labels/*.csv`).
- `scripts/evaluate.py`: hareket başına doğruluk, karışıklık matrisi (PNG), ortalama FPS ve kare başına gecikme; sonuçları `docs/figures/` ve `docs/results.md` dosyasına yazar.
- İsteğe bağlı: `experiments/baseline_mediapipe.py` ile parmak sayımı karşılaştırması.
- **Kabul:** Değerlendirme betiği tek komutla çalışır ve rapora girecek tüm grafikleri üretir.

### Aşama 9 — Rapor ve demo
- `docs/rapor.md`: Giriş, ilgili çalışmalar, yöntem (her boru hattı adımı + `docs/figures/` görselleri), deneyler, sonuçlar, kısıtlar (aydınlatma, ten rengine benzeyen arka plan, kol/yüz karışması), gelecek çalışmalar.
- `README.md`: kurulum, kullanım, kısayol tuşları.
- **Kabul:** Rapordaki her görsel `--save-steps` veya `evaluate.py` ile yeniden üretilebilir.

## 7. Claude Code için çalışma kuralları

- Bir aşamaya başlamadan önce o aşamanın planını 3–6 madde hâlinde yaz, sonra uygula.
- Görüntü işleme kodunu her zaman önce **sentetik veya kayıtlı karelerle** test et; kamerayı yalnızca kullanıcı denerken kullan (Claude Code ortamında kamera olmayabilir).
- Kamera veya GUI gerektiren bir şeyi doğrulayamıyorsan bunu açıkça söyle ve kullanıcının çalıştıracağı komutu ver.
- Eşik değerlerini değiştirdiğinde nedenini `config/default.yaml` içinde yorum olarak yaz.
- Bir kütüphane fonksiyonu kullanırken (ör. `cv2.convexityDefects`) docstring'de ne yaptığını ve hangi ders konusuna karşılık geldiğini bir cümleyle açıkla. Rapor yazarken bu açıklamalar kullanılacak.
- Büyük yeniden düzenlemelerden ve yeni bağımlılıklardan önce kullanıcıya sor.
- Commit mesajları Türkçe ve aşama önekli olsun: `[A4] parmak sayma için kusur açısı filtresi eklendi`.

## 8. Bilinen zorluklar

- **Yüz ve kol da ten rengidir.** Önlemler: aktif ROI, Haar ile yüz maskeleme, en büyük bileşen + bilek kesimi (sınırlayıcı kutunun alt kısmını el genişliğine göre kırpma).
- **Aydınlatma değişimi:** Y kanalını yok say; gerekirse kalibrasyonu yenile.
- **Ten rengine yakın arka plan** (ahşap masa, bej duvar): arka plan çıkarma ile AND işlemi uygula; raporda kısıt olarak yaz.
- **Tek parmak ve yumruk karışması:** solidity ve uzaklık oranı eşikleri config'ten ayarlanır.

## 9. İlerleme

Aşama bitince `[x]` yap ve tarih + bir satır not ekle.

Not: OpenCV `<5` sabit; OpenCV 5 `CascadeClassifier`'ı (Haar) ana paketten çıkardı.
Sentetik el üreticisi `src/handctrl/synthetic.py` (testler, evaluate --synthetic, tests/data).

- [x] Aşama 0 — İskelet (2026-12-11: pytest, ruff, --help geçiyor)
- [ ] Aşama 1 — Görüntü yakalama (2026-12-11: kod tamam; video dosyasıyla döngü doğrulandı, canlı kamera kullanıcıda bekliyor)
- [ ] Aşama 2 — Sabit eşikli ten segmentasyonu (2026-12-11: manuel YCrCb ±1 testi geçti; düz arka planda canlı maske kullanıcıda bekliyor)
- [x] Aşama 3 — Morfoloji ve el bölgesi (2026-12-11: manuel morfoloji/bileşen OpenCV ile birebir; gürültülü maske testleri geçti)
- [ ] Aşama 4 — Kontur, örtü ve parmak sayma (2026-12-11: sentetik 0-5 parmak %100; canlı gözle tutarlılık kullanıcıda bekliyor)
- [ ] Aşama 5 — Kalibrasyon ve dayanıklılık (2026-12-11: kod + MOG2/geri izdüşüm testleri; farklı ışık ve yüz testi canlı bekliyor)
- [x] Aşama 6 — Hareket sınıflandırma (2026-12-11: durum makinesi ve titreme bastırma testleri geçti)
- [ ] Aşama 7 — Bilgisayar kontrolü (2026-12-11: sahte arka uçla tık/sürükle/kaydır/FAILSAFE testleri geçti; gerçek fare canlı bekliyor)
  - 2026-12-11 kullanıcı geri bildirimi (yumrukla tık zor, imleç titriyor): sabit EMA yerine One Euro + lastik bant ölü bölge; POINT'ten çıkarken imleç dondurma ve tıkın 400 ms önceki konuma geri sarılması; one_finger_ratio 1.6, fist_min_solidity 0.80
  - 2026-12-14 kullanıcı geri bildirimi (klasik mod günlük kullanımda kötü): landmark modu eklendi; çimdik = bas/bırak, imleç işaret kökünü izler. Canlı ayar kullanıcıda bekliyor
- [x] Aşama 8 — Değerlendirme (2026-12-11: evaluate.py tek komutla tüm grafikleri üretiyor; gerçek veri kaydı kullanıcıda)
- [ ] Aşama 9 — Rapor ve demo (2026-12-11: README + rapor taslağı; gerçek kamera sonuçları [DOLDURULACAK])
