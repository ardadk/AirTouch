"""Karşılaştırma: MediaPipe el modeli (landmark modu) ↔ klasik boru hattı.

Kullanım:
    python experiments/baseline_mediapipe.py   # data/labels/*.csv içindeki videolar

İki yöntemin tek karelik ham hareket etiketi, gerçek etiketle karşılaştırılır (zamansal filtre
yok); NONE etiketli kareler atlanır.
"""

from __future__ import annotations

import sys

import numpy as np

from handctrl.app import Pipeline
from handctrl.config import ROOT, load_config
from handctrl.gestures import classify
from handctrl.landmarks import LandmarkPipeline

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import FINGERS, labeled_sequences  # noqa: E402


def main() -> int:
    cfg = load_config()
    seqs = labeled_sequences(ROOT / "data" / "labels", cfg)
    if not seqs:
        print("Etiketli video yok: önce python scripts/record_dataset.py")
        return 1
    ours, theirs = [], []
    for _name, label, frames in seqs:
        if label not in FINGERS:
            continue
        classic, model = Pipeline(cfg), LandmarkPipeline(cfg)
        for frame in frames:
            ours.append(classify(classic.process(frame).features, cfg.gestures).value == label)
            theirs.append(model.process(frame).gesture.value == label)
        model.close()
    print(f"Ham hareket doğruluğu ({len(ours)} kare)")
    print(f"  Klasik boru hattı : {np.mean(ours):.3f}")
    print(f"  MediaPipe modeli  : {np.mean(theirs):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
