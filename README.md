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

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt  # paketi de düzenlenebilir kurar
```

> OpenCV `<5` olarak sabitlenmiştir: OpenCV 5, yüz maskelemede kullanılan Haar kaskadını
> (`CascadeClassifier`) ana paketten çıkardı.

Landmark modunun modeli (7,8 MB) git'te tutulmaz, bir kez indirin:

```bash
curl --create-dirs -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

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

| Hareket | El | Eylem |
|---|---|---|
| `POINT` | yalnız işaret parmağı açık | imleci taşı |
| `PINCH` | başparmak + işaret ucu birleşik | sol tuşu basılı tut; ayırınca bırakır (tık / sürükle) |
| `TWO` | işaret + orta | yukarı/aşağı hareketle kaydır |
| `THREE` | işaret + orta + yüzük | sağ tık |
| `PALM`, `FIST` | açık avuç, yumruk | duraklat |

İmleç işaret parmağının **kök boğumunu** izler (sarı nokta): çimdik yaparken kaymaz. Ayarlar
`config/default.yaml` içindeki `landmark` bölümündedir.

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
python experiments/compare_color_spaces.py  # YCrCb vs HSV vs geri izdüşüm
python experiments/baseline_mediapipe.py    # klasik hat ↔ MediaPipe modeli
```

Proje raporu: [`docs/rapor.md`](docs/rapor.md).
