# HandCtrl: Ten Rengi Segmentasyonu ile Gerçek Zamanlı El Hareketi Kontrolü

*Trakya Üniversitesi, Sayısal Görüntü İşleme dersi dönem projesi (rapor taslağı)*

> **Taslak notu:** Bu rapordaki sayısal sonuçlar şimdilik **sentetik** karelerden üretilmiştir
> (`python scripts/evaluate.py --synthetic`). Gerçek kamera sonuçları için
> `python scripts/record_dataset.py` ile veri kaydedilip `python scripts/evaluate.py`
> çalıştırılmalı ve §5 ile §6 güncellenmelidir. `[DOLDURULACAK]` ile işaretli yerler bunlardır.

## 1. Giriş

Fare ve klavye yerine elle bilgisayar kontrolü; sunum yaparken, mutfak veya laboratuvar gibi
eldivenli/kirli ortamlarda ve erişilebilirlik uygulamalarında kullanışlıdır. Güncel çözümler
çoğunlukla derin öğrenme tabanlı el işaret noktası modellerine (ör. MediaPipe Hands) dayanır.
Bu projede ise amaç, **dersin konularıyla** (renk uzayları, eşikleme, morfoloji, bağlı bileşen
analizi, kontur ve şekil analizi, histogram işlemleri) uçtan uca çalışan, her adımı
görselleştirilebilen ve ölçülebilen bir boru hattı kurmaktır.

Sistem, web kamerası görüntüsünde eli ten rengiyle bulur, parmak sayısını dışbükeylik
kusurlarından çıkarır, beş hareketi (`POINT`, `FIST`, `TWO`, `THREE`, `PALM`) tanır ve bunları
imleç hareketi, tıklama, sürükleme, kaydırma ve sağ tıklamaya çevirir. Çekirdek boru hattında
derin öğrenme kullanılmaz.

## 2. İlgili çalışmalar

- **Ten rengi tespiti:** Chai ve Ngan (1999), YCrCb uzayında `Cr ∈ [133, 173]`,
  `Cb ∈ [77, 127]` aralığının farklı ten tonlarında kararlı olduğunu göstermiştir. Vezhnevets
  vd. (2003) ve Kakumanu vd. (2007), renk uzayı seçimi ile parametrik ve parametrik olmayan
  ten modellerini karşılaştıran derlemelerdir.
- **Histogram geri izdüşümü:** Swain ve Ballard (1991), renk histogramıyla nesne
  konumlandırma yöntemini tanıtmıştır. Kalibrasyonda kullanılan geri izdüşüm bu yönteme dayanır.
- **Arka plan modelleme:** Zivkovic (2004), uyarlanabilir Gauss karışım modelini (MOG2)
  önermiştir.
- **Yüz tespiti:** Viola ve Jones (2001), Haar benzeri öznitelikler, integral görüntü ve
  kademeli sınıflandırıcıyla gerçek zamanlı yüz tespiti yapmıştır.
- **Kontur ve şekil:** Suzuki ve Abe (1985) sınır takibi, Douglas ve Peucker (1973) çokgen
  sadeleştirme, Sklansky (1982) dışbükey örtü algoritmalarını sunmuştur.
- **Karşılaştırma için:** Zhang vd. (2020), MediaPipe Hands (CNN tabanlı 21 el işaret noktası).
  Yalnızca `experiments/baseline_mediapipe.py` içinde, isteğe bağlı olarak kullanılır.

## 3. Yöntem

Boru hattının tamamı `src/handctrl/app.py: Pipeline.process` içindedir. Her adım ara görüntüsünü
`FrameResult.steps` sözlüğüne yazar. `--debug` bunları mozaik olarak gösterir, `--save-steps` ve
`evaluate.py` de PNG olarak kaydeder. Tüm eşikler `config/default.yaml` dosyasındadır.

![Boru hattının tüm adımları](figures/adimlar_mozaik.png)

*Şekil 1: Sentetik bir açık avuç karesinde boru hattının ara adımları
(`python scripts/evaluate.py --synthetic`).*

### 3.1 Görüntü yakalama ve önişleme (`capture.py`, `preprocess.py`)

Kare ayna çevrilir (el sağa gidince imleç de sağa gitsin), 640×480 boyutuna getirilir ve 5×5
Gauss çekirdeğiyle konvolüsyona sokulur (alçak geçiren filtre). Bu, sensör gürültüsünün
eşikleme sınırında tuz-biber lekeleri üretmesini azaltır. Görüntünün sağ bölümü **aktif ROI**
olarak alınır (`roi: [0.45, 0, 1, 0.85]`). Böylece yüz çoğunlukla dışarıda kalır, alt şerit de
kolun bir kısmını keser.

### 3.2 Ten rengi segmentasyonu (`segmentation.py`)

**YCrCb eşikleme (varsayılan).** BT.601 dönüşümü:

```
Y  = 0.299 R + 0.587 G + 0.114 B
Cr = (R − Y)·0.713 + 128
Cb = (B − Y)·0.564 + 128
```

Parlaklık (Y) aydınlatmayla güçlü biçimde değiştiğinden tam aralıkta bırakılır. Yalnızca
renklilik kanallarına çift eşik uygulanır (`cv2.inRange`). Dönüşümün NumPy sürümü
`manual/color.py` içindedir ve OpenCV'den en fazla ±1 farklıdır (`test_ycrcb_within_one`).

**HSV eşikleme** karşılaştırma için vardır. Ton (H) ve doygunluk (S) aydınlatma rengine daha
duyarlıdır.

**Histogram geri izdüşümü (kalibrasyon).** `--calibrate` modunda kullanıcı elini ekrandaki 3×3
kutunun üzerine koyar. Kutulardaki piksellerden 32×32 kutulu Cr–Cb ortak histogramı çıkarılır
(`cv2.calcHist`, NumPy sürümü `manual/histogram.py`), birden fazla örnek toplanıp min-max ile
0–255'e ölçeklenir. Çalışma anında her pikselin (Cr, Cb) kutusundaki histogram değeri, o
pikselin ten olma olasılığıdır (`cv2.calcBackProject`). Olasılık haritası disk çekirdeğiyle
yumuşatılıp eşiklenir.

![Renk uzayı karşılaştırması](figures/karsilastirma_hand_5.png)

*Şekil 2: Girdi | YCrCb | HSV | geri izdüşüm | olasılık haritası
(`python experiments/compare_color_spaces.py`). [DOLDURULACAK: farklı ışık koşullarındaki
gerçek kamera kareleriyle yeniden üretilmeli.]*

### 3.3 Yüz maskeleme ve arka plan çıkarma (`background.py`)

- **Yüz:** Haar kaskadı (Viola–Jones) yarı çözünürlüklü, histogramı eşitlenmiş gri görüntüde
  her 5 karede bir çalışır (yaklaşık 10 ms sürdüğü için). Bulunan yüz kutusu kenar payıyla ve
  boynu kapsayacak biçimde aşağı uzatılarak maskeden silinir.
- **Arka plan (isteğe bağlı, `--background`):** MOG2 ilk 30 karede tam hızla öğrenir, sonra
  çok düşük öğrenme hızıyla (`0.0005`) devam eder. Bu sayede hareketsiz tutulan el hemen arka
  plana karışmaz. Hareket maskesi genişletilip ten maskesiyle AND'lenir. Ahşap masa veya bej
  duvar gibi ten rengine yakın arka planlar için tasarlanmıştır.

### 3.4 Morfoloji ve el bölgesi (`morphology.py`)

1. **Medyan filtre (5×5):** kalan tuz-biber gürültüsünü siler.
2. **Açma (eliptik, 5 px):** erozyon ardından genişleme; yapı elemanından küçük yanlış
   pozitifleri yok eder.
3. **Kapama (eliptik, 7 px):** genişleme ardından erozyon; el içindeki küçük delikleri kapatır.
   9 px'lik çekirdek, birbirine yakın parmakların arasını da doldurabildiği için 7 px seçildi.
4. **En büyük bağlı bileşen** (8 komşuluk, `cv2.connectedComponentsWithStats`). Alanı 3000
   pikselden küçükse "el yok" sayılır.
5. **Delik doldurma:** kenardan flood fill ile dış arka plan boyanır; boyanmayan sıfırlar
   deliktir.
6. **Bilek kesimi:** Uzaklık dönüşümünün (`cv2.distanceTransform`) maksimumu, en büyük iç teğet
   dairenin merkezini (avuç merkezi `c`) ve yarıçapını (`r`) verir. `c_y + 1.3·r` satırının
   altı kol sayılıp silinir. Kol bırakılırsa ağırlık merkezi aşağı kayar ve sınırlayıcı kutu
   uzar, bu da kusur eşiklerini bozar.

**Elle yazılmış sürümler.** `manual/morphology.py`, yapı elemanının her "1" konumu için
görüntüyü kaydırır; erozyonda kaydırılmış kopyaların AND'ini, genişlemede OR'unu alır.
OpenCV'nin kenar kuralı da uygulanır (erozyonda görüntü dışı 1, genişlemede 0 sayılır).
`manual/components.py` iki geçişli etiketlemenin **koşu uzunluğu** sürümüdür: satırlardaki
ardışık 1 dizileri bulunur, üst satırla temas eden koşular birleşim-bul (union-find) yapısında
birleştirilir. Testlerde iki implementasyon da OpenCV ile piksel piksel aynı sonucu verir
(`tests/test_manual_vs_opencv.py`, 3/5/9 px çekirdekler ve asimetrik çekirdek; 4 ve 8
komşuluk). `--manual` ile tüm boru hattı bu sürümlerle çalışır: sentetik karede kare başına
yaklaşık 24 ms, OpenCV ile yaklaşık 5 ms.

### 3.5 Kontur, dışbükey örtü ve kusurlar (`contour.py`)

En büyük dış kontur (`cv2.findContours`, Suzuki–Abe) Douglas–Peucker ile çevre uzunluğunun
%0.3'ü toleransla sadeleştirilir. Ardından dışbükey örtü indeksleri (`cv2.convexHull`) ve
dışbükeylik kusurları (`cv2.convexityDefects`) hesaplanır. Her kusur, örtünün bir kenarı ile
kontur arasındaki girintidir: başlangıç ve bitiş noktası (örtü üzerinde), en derin nokta ve
derinlik. Ağırlık merkezi momentlerden bulunur: `(m10/m00, m01/m00)`.

### 3.6 Öznitelikler ve parmak sayma (`features.py`)

Bir kusurun **parmak arası** sayılması için üç koşulun hepsi sağlanmalıdır:

- **Derinlik** > 0.10 × sınırlayıcı kutu yüksekliği (ölçekten bağımsızlık).
- **Açı** < 90°. Kusur noktasındaki açı kosinüs teoreminden hesaplanır:
  `cos θ = (b² + c² − a²) / 2bc`. Parmak arası girintiler dar açılıdır; parmak ile avuç
  kenarı arasındaki sığ girintiler genellikle 120°'nin üzerindedir.
- **Konum:** kusur noktası ağırlık merkezinin `0.10·h` payından daha aşağıda olmamalıdır (bilek
  ve kol kenarındaki kusurları eler).

Parmak sayısı = geçerli kusur sayısı + 1. Hiç kusur yoksa tek parmak ile yumruk arasında
**uzaklık oranı** karar verir: en uzak örtü noktasının merkeze uzaklığının eşdeğer yarıçapa
(`√(alan/π)`) oranı. Bu oran 1.5'ten büyükse sonuç 1 parmaktır. **Solidity**
(`alan / örtü alanı`) ise sınıflandırıcıda kullanılır: 0 parmaklı ama solidity'si 0.85'in
altında olan şekil yumruk değil, belirsiz sayılır. **Parmak ucu**, merkezin üstünde kalan ve
merkeze en uzak olan örtü noktasıdır. **Yönelim**, ikinci dereceden merkezi momentlerden
`θ = ½·atan2(2μ11, μ20 − μ02)` ile bulunur.

![Örnek overlay](figures/ornek_THREE.png)

*Şekil 3: Kontur (yeşil), örtü (mavi), geçerli kusurlar (kırmızı), elenen kusurlar (koyu
kırmızı), ağırlık merkezi (beyaz), parmak ucu (sarı).*

### 3.7 Hareket sınıflandırma ve zamansal kararlılık (`gestures.py`)

Tek karelik **ham etiket**, parmak sayısının config'teki eşlemeyle harekete çevrilmesidir
(0→FIST, 1→POINT, 2→TWO, 3→THREE, 4/5→PALM). Açık avuçta başparmak kusuru sık kaçırıldığı için
4 parmak da PALM sayılır. Ham etiket gürültülüdür. Bu yüzden son **N = 5** karede çoğunluk
oylaması yapılır ve bir hareketin aktif olması için en az **k = 4** oy gerekir. Yeterli
çoğunluk yoksa mevcut durum korunur; hızlı geçişlerde etiket titremez. Durum makinesi
`GESTURE_START`, `GESTURE_HOLD` ve `GESTURE_END` olaylarını üretir.

### 3.8 İmleç izleme ve kontrol (`tracking.py`, `controller.py`)

Kamera görüntüsündeki aktif dikdörtgen ekrana doğrusal olarak eşlenir; bir kamera pikseli
ekranda yaklaşık 7 piksele karşılık gelir. İlk sürümde sabit EMA (`α = 0.3`) kullanıldı.
Canlı denemede imleç el titremesiyle kaydığı için iki değişiklik yapıldı:

- **One Euro filtresi** (Casiez vd., 2012): kesim frekansı hıza göre ayarlanan EMA,
  `fc = min_cutoff + β·|hız|` ve `α = 1 / (1 + 1/(2π·fc·Δt))`. El dururken fc düşüktür ve
  titreme bastırılır; hızlı harekette fc yükselir ve gecikme kalkar.
- **Lastik bant ölü bölge** (3 kamera pikseli): filtrelenmiş nokta imlece bu mesafeden
  yakınsa imleç kıpırdamaz; uzaklaşırsa yalnızca aşan kadar çekilir. Eski "eşik aşılınca
  atla" biçimi küçük hareketlerde ~20 ekran piksellik sıçramalar üretiyordu.

| Titreme (σ, kamera px) | Sabit EMA, imleç sapması | One Euro + lastik bant |
|---|---|---|
| 2 | 34 ekran px | 3 ekran px |
| 3 | 50 ekran px | 9 ekran px |

*Sentetik titreme; 150 karelik dizilerde imlecin oynama aralığı (en büyük − en küçük), 8
tohumun ortalaması. 300 kamera px/s hızla hareket ederken imleç yaklaşık 54 ekran pikseli
geriden gelir (sabit EMA: 196). Durunca ölü bölge nedeniyle hedefin yaklaşık 20 ekran
pikseli gerisinde kalır.*

POINT'te parmak ucu, diğer hareketlerde ağırlık merkezi izlenir; çapa değişirken imleç
sıçramasın diye aradaki fark ofset olarak saklanır. **Tık konumu:** el POINT'ten yumruğa
kapanırken parmak kıvrılır ve uç aşağı iner; imleç onu izlerse tık hedeften kayar. Bu yüzden
ham etiket POINT olmaktan çıktığı anda imleç dondurulur ve tık, `click_rewind_ms` (400 ms)
önceki parmak ucu konumunda yapılır.

Eylemler yalnızca durum **geçişinde** tetiklenir: FIST'e geçişte sol tık, 0.8 s tutulursa
`mouseDown` ile sürükleme, THREE'ye geçişte sağ tık. Tıklamalar arasında 400 ms bekleme
süresi vardır. TWO'da parmak ucunun dikey hareketi her 8 pikselde bir tekerlek çentiği
kaydırma üretir. **Güvenlik:** kontrol kapalı başlar (`dry_run: true`, eylemler yalnızca
konsola yazılır) ve `c` tuşuyla açılır. `pyautogui.FAILSAFE` açıktır; tetiklenirse kontrol
otomatik kapanır. İmleç, ekran köşelerinden 2 px uzakta tutulur ki el hareketi FAILSAFE'i
yanlışlıkla tetiklemesin.

## 4. Deneyler

**Deney düzeneği.**

- *Sentetik:* `src/handctrl/synthetic.py` avuç dairesi, n adet yuvarlak uçlu dikdörtgen parmak
  ve alttan giren bir koldan oluşan el çizer. Üzerine Gauss gürültüsü (σ = 6) ve 25 küçük ten
  renkli leke eklenir. Değerlendirmede her hareket için 8 dizi × 40 kare üretilir; el yarıçapı
  (45–65 px), konum, parmak açıklığı (24–34°) ve eğim (±12°) rastgeledir, dizi içinde konum
  ±3 px titrer. Her dizinin ilk 10 karesi (geçiş ve filtrenin ısınması) sayılmaz.
- *Gerçek:* `scripts/record_dataset.py` her hareket için 3 s geri sayım ve 4 s kayıt yapar,
  kare → etiket CSV'si yazar. [DOLDURULACAK: katılımcı sayısı, ışık koşulları (gün ışığı,
  floresan, loş), arka planlar, kamera modeli, dizüstü bilgisayar işlemcisi.]

**Ölçütler.** Hareket başına doğruluk (duyarlılık), karışıklık matrisi, ortalama ve %95
dilimdeki kare başına işlem süresi ve adım başına süreler. Hepsi tek komutla üretilir:
`python scripts/evaluate.py [--synthetic]` (→ `docs/results.md`, `docs/figures/`).

**Birim testleri.** `pytest -q`: 117 test. Bunlar arasında manuel ↔ OpenCV eşdeğerliği,
gürültülü maskenin tek ve deliksiz bölgeye indirgenmesi, 3 yarıçap × 3 eğimde 0–5 parmak sayımı,
durum makinesi olay sırası ve titreme bastırma, sahte arka uçla tık, bekleme süresi, sürükleme,
kaydırma, dry-run ve FAILSAFE davranışı vardır.

## 5. Sonuçlar

### 5.1 Sentetik veri

| Ölçüt | Değer |
|---|---|
| Genel doğruluk (ham / çoğunluk oylaması) | 1.000 / 1.000 (1440 kare) |
| Kare başına işlem süresi (ortalama) | ~4–7 ms (makine yüküne göre) |
| Hedef | ≥ 25 FPS, < 30 ms ✔ |

![Karışıklık matrisi](figures/confusion_matrix.png)
![Adım süreleri](figures/stage_timings.png)

Sentetik veri, yöntemin **doğru uygulandığını** gösterir ama gerçek performansın ölçüsü
**değildir**: el şekli idealdir, arka plan ten renginden açıkça ayrıdır ve aydınlatma
değişmez. En pahalı adım morfolojidir (~3 ms; medyan, açma, kapama, bileşen analizi ve uzaklık
dönüşümü).

### 5.2 Gerçek kamera

[DOLDURULACAK: `python scripts/evaluate.py` çıktısındaki tablo ve grafikler; YCrCb ile
kalibre edilmiş geri izdüşümün aynı kayıtlardaki karşılaştırması
(`--method backproject` için config'te `segmentation.method` değiştirilerek); isteğe bağlı
MediaPipe karşılaştırması (`experiments/baseline_mediapipe.py`).]

## 6. Kısıtlar

- **Aydınlatma:** Y kanalını yok saymak parlaklık değişimine dayanıklılık sağlar, fakat ışığın
  rengi (sarı akkor ↔ mavimsi gün ışığı) Cr/Cb'yi de kaydırır. Bu durumda kalibrasyon
  yenilenmelidir.
- **Ten rengine yakın arka plan** (ahşap masa, bej duvar): sabit eşik başarısız olur. MOG2
  ile AND bunu hafifletir ama hareketsiz bir el zamanla arka plana karışabilir.
- **Kol ve yüz karışması:** ROI, Haar ile yüz maskeleme ve bilek kesimi kullanılır. Bilek
  kesimi kolun alttan girdiğini varsayar; yandan giren kolda başarısız olabilir. Haar yalnızca
  önden yüzü bulur, profil yüz maskelenmez.
- **Tek parmak / yumruk:** sıfır kusur durumunda karar tek bir orana (1.5) dayanır. Kameraya
  doğru uzatılan parmak kısa göründüğünden yumruk sanılabilir.
- **Başparmak:** başparmak–işaret parmağı kusuru çoğu zaman merkez hizasında ya da altındadır.
  Bunun için merkez koşuluna pay verilmiş ve 4 parmak da PALM sayılmıştır.
- **Tek el:** en büyük bileşen seçildiğinden iki el desteklenmez.

## 7. Gelecek çalışmalar

- İmleç için One Euro yerine sabit hızlı Kalman filtresi ile karşılaştırma.
- Kalibrasyonun çalışma sırasında, yüksek güvenli el piksellerinden yavaşça güncellenmesi
  (uyarlanabilir ten modeli).
- Parmak ucu izleme için kontur eğriliği (k-eğriliği) ile kusur yöntemlerinin birleştirilmesi.
- Dinamik hareketler (sallama, kaydırma jesti) için parmak ucu yörüngesi öznitelikleri.

## Kaynaklar

- Chai, D., & Ngan, K. N. (1999). Face segmentation using skin-color map in videophone
  applications. *IEEE Trans. Circuits and Systems for Video Technology*, 9(4), 551–564.
- Douglas, D. H., & Peucker, T. K. (1973). Algorithms for the reduction of the number of points
  required to represent a digitized line or its caricature. *Cartographica*, 10(2), 112–122.
- Kakumanu, P., Makrogiannis, S., & Bourbakis, N. (2007). A survey of skin-color modeling and
  detection methods. *Pattern Recognition*, 40(3), 1106–1122.
- Sklansky, J. (1982). Finding the convex hull of a simple polygon. *Pattern Recognition
  Letters*, 1(2), 79–83.
- Suzuki, S., & Abe, K. (1985). Topological structural analysis of digitized binary images by
  border following. *CVGIP*, 30(1), 32–46.
- Swain, M. J., & Ballard, D. H. (1991). Color indexing. *IJCV*, 7(1), 11–32.
- Vezhnevets, V., Sazonov, V., & Andreeva, A. (2003). A survey on pixel-based skin color
  detection techniques. *Proc. GraphiCon*.
- Viola, P., & Jones, M. (2001). Rapid object detection using a boosted cascade of simple
  features. *CVPR*.
- Zhang, F., vd. (2020). MediaPipe Hands: On-device real-time hand tracking. *arXiv:2006.10214*.
- Casiez, G., Roussel, N., & Vogel, D. (2012). 1€ filter: A simple speed-based low-pass filter
  for noisy input in interactive systems. *CHI*.
- Zivkovic, Z. (2004). Improved adaptive Gaussian mixture model for background subtraction.
  *ICPR*.

## Ek: Görsellerin yeniden üretimi

| Görsel | Komut |
|---|---|
| `adimlar_*.png`, `ornek_*.png`, `confusion_matrix.png`, `per_class_accuracy.png`, `latency_hist.png`, `stage_timings.png` | `python scripts/evaluate.py --synthetic` (gerçek veri için bayraksız) |
| `karsilastirma_*.png` | `python experiments/compare_color_spaces.py [kareler/videolar]` |
| `adim_<kare>_*.png` (canlı) | `python -m handctrl --save-steps` veya çalışırken `s` |
