# HandCtrl: Ten Rengi Segmentasyonu ile Gerçek Zamanlı El Hareketi Kontrolü

Trakya Üniversitesi, Sayısal Görüntü İşleme dersi dönem projesi. Web kamerası görüntüsünde el,
yalnızca **klasik görüntü işleme** ile bulunur: ten rengi segmentasyonu, morfoloji, kontur
analizi, dışbükey örtü ve dışbükeylik kusurları. Bulunan parmak sayısı ve hareket, fare ve klavye
komutlarına çevrilir. Bu klasik hatta derin öğrenme yoktur.

Günlük kullanım için ayrıca yapay zekâ tabanlı bir **landmark modu** (MediaPipe el modeli) vardır
ve varsayılan olarak o çalışır. Klasik hat `--tracker classic` ile açılır; rapor ve `evaluate.py`
klasik hattı kullanır.

```
Kare → önişleme → ten maskesi (YCrCb / HSV / geri izdüşüm) → [yüz maskesi, MOG2]
     → medyan → açma → kapama → en büyük bileşen → delik doldurma → bilek kesimi
     → kontur → örtü → kusurlar → parmak sayısı → çoğunluk oylaması → durum makinesi
     → imleç (One Euro + ölü bölge) → fare/klavye
```

## Kurulum

**Python 3.10, 3.11 veya 3.12** kullanın: MediaPipe daha yeni sürümler için paket yayımlamayabilir.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # "betik çalıştırma devre dışı" hatasında, bir kez:
                                    # Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt     # paketi de düzenlenebilir kurar

# Landmark modunun modeli (7,8 MB, git'te tutulmaz). PowerShell'de "curl" başka bir komuttur,
# "curl.exe" yazın:
curl.exe --create-dirs -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

python -m handctrl
```

`cmd.exe` kullanıyorsanız sanal ortamı `.venv\Scripts\activate.bat` ile açın.

### macOS / Linux

```bash
python3.12 -m venv .venv          # macOS: brew install python@3.12
source .venv/bin/activate
pip install -r requirements.txt

curl --create-dirs -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

python -m handctrl
```

> OpenCV `<5` olarak sabitlenmiştir: OpenCV 5, yüz maskelemede kullanılan Haar kaskadını
> (`CascadeClassifier`) ana paketten çıkardı.

### İzinler ve işletim sistemine özel notlar

**Windows**

- **Kamera izni:** Ayarlar → Gizlilik ve güvenlik → Kamera → "Masaüstü uygulamalarının
  kameranıza erişmesine izin verin" açık olmalı.
- **Birden fazla kamera** varsa doğru olanı seçin: `python -m handctrl --camera 1`.
- **Masaüstü geçişi** (açık avuçla savurma) `Ctrl+Win+←/→` gönderir; en az iki sanal
  masaüstü gerekir (`Win+Tab` → "Yeni masaüstü").
- **Yönetici olarak çalışan pencereler** (Görev Yöneticisi, kurulum sihirbazları) normal
  yetkiyle çalışan bir programın fare olaylarını kabul etmez. Bunları da kontrol etmek için
  terminali "Yönetici olarak çalıştır" ile açın.
- Kaydırmanın her adımı bir tekerlek çentiğidir (`scroll_amount: 120`); ekran ölçeklendirmesi
  (%125, %150) otomatik hesaba katılır.

**macOS**

- **Kamera:** İlk açılışta terminal için kamera izni istenir (Sistem Ayarları → Gizlilik ve
  Güvenlik → Kamera).
- **Fare kontrolü:** Sistem Ayarları → Gizlilik ve Güvenlik → **Erişilebilirlik** altında
  kullandığınız terminale (Terminal, iTerm, VS Code) izin verin; yoksa imleç hareket etmez.
- **iPhone kamerası** (Süreklilik Kamerası) bağlıysa 0 numaralı kamera o olabilir;
  `--camera` ile seçin veya iPhone'u uzaklaştırın.
- **Masaüstü geçişi** `Ctrl+←/→` gönderir (Sistem Ayarları → Klavye → Klavye Kısayolları →
  Mission Control'de varsayılan açık).
- Fare olayları macOS'ta pyautogui yerine doğrudan Quartz ile gönderilir
  (`src/handctrl/macmouse.py`): beklemesiz akıcı imleç, gerçek sürükleme ve çift tık.

## Kullanım

```bash
python -m handctrl                      # landmark modu (kontrol KAPALI başlar)
python -m handctrl --tracker classic    # klasik ten rengi hattı
python -m handctrl --tracker classic --debug   # tüm ara adımlar mozaik pencerede
python -m handctrl --calibrate          # elinizden ten rengi histogramı öğren, sonra çalış
python -m handctrl --method backproject # kayıtlı kalibrasyonu kullan
python -m handctrl --background         # MOG2 arka plan çıkarma (ten rengine yakın arka plan)
python -m handctrl --manual             # elle yazılmış NumPy algoritmalarıyla çalış
python -m handctrl --tracker classic --video data/raw/ornek.mp4 --debug
python -m handctrl --video tests/data/hand_5.png --save-steps   # adımları docs/figures/'a yaz
```

`--calibrate`, `--method`, `--background`, `--manual` ve `--save-steps` klasik modu seçer.

Klasik modda elinizi görüntünün **sağ tarafındaki gri ROI kutusunda** tutun; kol alttan girmelidir.

### Kısayol tuşları (görüntü penceresi odaktayken)

| Tuş | İşlev |
|---|---|
| `c` | Fare/klavye kontrolünü aç/kapat (varsayılan: kapalı, yalnızca konsola yazar) |
| `d` | Ara adımlar mozaiğini göster/gizle |
| `s` | O anki karenin ara adımlarını `docs/figures/` altına kaydet |
| `b` | Arka plan modelini sıfırla (`--background` ile) |
| `q` / `ESC` | Çıkış |

**Güvenlik:** Fareyi ekranın bir köşesine götürmek (pyautogui FAILSAFE) kontrolü hemen kapatır.

### Hareketler: landmark modu (varsayılan)

![Landmark modu hareket kartı](hareketler_landmark.svg)

| Hareket | El | Eylem |
|---|---|---|
| `POINT` | yalnız işaret parmağı açık | imleci taşı |
| `PINCH` | başparmak + işaret ucu birleşik | sol tuşu basılı tut; ayırınca bırakır (tık, çift tık, sürükle) |
| `PINCH_PINKY` | başparmak ucu serçe parmağı ucuna değer (diğer üçü açık) | sağ tık |
| `FIST` | yumruk (250 ms tut) | eli bilekten yukarı/aşağı hareket ettirerek kaydır |
| `PALM` | açık avuç, sağa/sola hızlı savur | masaüstü geçişi (macOS Ctrl+←/→, Windows Ctrl+Win+←/→) |
| `TWO`, `THREE` | 2 / 3 parmak | eylem yok |

İmleç işaret parmağının **kök boğumunu** izler (sarı nokta): çimdik yaparken kaymaz.
Görüntüdeki gri kare ekranın tamamına eşlenir; elinizi bu karenin içinde tutun. Yumrukla
kaydırma terstir (el aşağı → sayfa yukarı); `controller.scroll_invert: false` ile çevrilir.
Ayarlar `config/default.yaml` içindeki `landmark` ve `controller` bölümlerindedir. Hareket kartı
ayarlardan üretilir: `python scripts/make_gesture_card.py`.

### Hareketler: klasik mod

| Hareket | El | Eylem |
|---|---|---|
| `POINT` | 1 parmak | imleci taşı |
| `FIST` | yumruk | sol tık; 0.8 s tutulursa sürükle |
| `TWO` | 2 parmak | parmağı yukarı/aşağı hareket ettirerek kaydır |
| `THREE` | 3 parmak | sağ tık |
| `PALM` | açık avuç | duraklat |

Eşlemeler ve tüm eşikler `config/default.yaml` içindedir. Örneğin `PALM: key:space` ile avuç
boşluk tuşuna basar.

## Test, lint, değerlendirme

```bash
pytest -q
ruff check src tests && ruff format src tests

python scripts/record_dataset.py          # her hareket için etiketli kısa video kaydet
python scripts/evaluate.py                # doğruluk, karışıklık matrisi, FPS → docs/results.md
python scripts/evaluate.py --synthetic    # kamera olmadan, sentetik kareler
python scripts/make_gesture_card.py       # landmark hareket kartı → hareketler_landmark.svg
python experiments/compare_color_spaces.py  # YCrCb vs HSV vs geri izdüşüm
python experiments/baseline_mediapipe.py    # klasik hat ↔ MediaPipe modeli
```

Proje raporu: [`docs/rapor.md`](docs/rapor.md).
