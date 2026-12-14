"""İSTEĞE BAĞLI karşılaştırma: MediaPipe Hands ile parmak sayımı ↔ klasik boru hattı.

Çekirdek boru hattında derin öğrenme yoktur; bu betik yalnızca rapordaki karşılaştırma içindir.
MediaPipe ayrı kurulmalıdır (requirements.txt'te yoktur):
    pip install "mediapipe<0.10.30"   # mp.solutions.hands API'si içeren sürüm

Kullanım:
    python experiments/baseline_mediapipe.py   # data/labels/*.csv içindeki videolar

Etiketten beklenen parmak sayısı (POINT=1, FIST=0, TWO=2, THREE=3, PALM=5) ile iki yöntemin
sayımları karşılaştırılır; NONE etiketli kareler atlanır.
"""

from __future__ import annotations

import sys

import cv2
import numpy as np

from handctrl.app import Pipeline
from handctrl.config import ROOT, load_config

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import FINGERS, labeled_sequences  # noqa: E402

TIPS, PIPS = [8, 12, 16, 20], [6, 10, 14, 18]  # MediaPipe el işaret noktası indeksleri


def mediapipe_count(landmarks, handedness: str) -> int:
    """Parmak ucu PIP ekleminin üstündeyse açık; başparmak x ekseninde karşılaştırılır."""
    lm = landmarks.landmark
    n = sum(lm[t].y < lm[p].y for t, p in zip(TIPS, PIPS, strict=True))
    thumb_open = lm[4].x < lm[3].x if handedness == "Right" else lm[4].x > lm[3].x
    return n + int(thumb_open)


def main() -> int:
    try:
        import mediapipe as mp
    except ImportError:
        print("mediapipe kurulu değil (isteğe bağlı). Bkz. dosya başındaki açıklama.")
        return 1
    cfg = load_config()
    seqs = labeled_sequences(ROOT / "data" / "labels", cfg)
    if not seqs:
        print("Etiketli video yok: önce python scripts/record_dataset.py")
        return 1
    ours, theirs = [], []
    with mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.5) as hands:
        for _name, label, frames in seqs:
            if label not in FINGERS:
                continue
            pipe = Pipeline(cfg)
            for frame in frames:
                r = pipe.process(frame)
                ours.append((r.features.finger_count if r.features else -1) == FINGERS[label])
                res = hands.process(cv2.cvtColor(r.frame, cv2.COLOR_BGR2RGB))
                if res.multi_hand_landmarks:
                    side = res.multi_handedness[0].classification[0].label
                    n = mediapipe_count(res.multi_hand_landmarks[0], side)
                else:
                    n = -1
                theirs.append(n == FINGERS[label])
    print(f"Parmak sayımı doğruluğu ({len(ours)} kare)")
    print(f"  Klasik boru hattı : {np.mean(ours):.3f}")
    print(f"  MediaPipe Hands   : {np.mean(theirs):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
