"""Etiketli test videosu kaydı: her hareket için kısa bir video ve kare → etiket CSV'si.

Kullanım:
    python scripts/record_dataset.py                       # tüm hareketler, 4 s
    python scripts/record_dataset.py --gestures POINT FIST --seconds 6 --session ali_lamba

Çıktılar: data/raw/<oturum>_<HAREKET>.mp4 (ham, ayna çevrilmemiş kareler) ve
data/labels/<oturum>.csv (video,frame,label). Değerlendirme: python scripts/evaluate.py
"""

from __future__ import annotations

import argparse
import csv
import time

import cv2

from handctrl.capture import FrameSource
from handctrl.config import ROOT, load_config
from handctrl.types import Gesture
from handctrl.visualize import put_lines

HINTS = {
    "POINT": "isaret parmagi",
    "FIST": "yumruk",
    "TWO": "iki parmak (V)",
    "THREE": "uc parmak",
    "PALM": "acik avuc, 5 parmak",
    "NONE": "el yok (elinizi ROI'den cekin)",
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--gestures",
        nargs="+",
        default=[g.value for g in Gesture if g.value not in ("NONE", "PINCH", "PINCH_PINKY")]
        + ["NONE"],
        choices=[g.value for g in Gesture],
    )
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--countdown", type=float, default=3.0)
    p.add_argument("--camera", type=int, default=None)
    p.add_argument("--session", default=time.strftime("oturum_%Y%m%d_%H%M%S"))
    args = p.parse_args(argv)

    cfg = load_config()
    c = cfg.capture
    cam = args.camera if args.camera is not None else c.source
    src = FrameSource(cam, c.width, c.height, mirror=False)  # ham kaydet; ayna oynatmada
    raw_dir, label_dir = ROOT / "data" / "raw", ROOT / "data" / "labels"
    raw_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    x0, y0, x1, y1 = cfg.preprocess.roi
    try:
        for g in args.gestures:
            video_rel = f"data/raw/{args.session}_{g}.mp4"
            writer = None
            start = time.monotonic()
            n = 0
            while True:
                frame = src.read()
                if frame is None:
                    return 1
                elapsed = time.monotonic() - start
                recording = elapsed >= args.countdown
                if recording:
                    if writer is None:
                        h, w = frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(ROOT / video_rel), fourcc, 30, (w, h))
                    writer.write(frame)
                    rows.append({"video": video_rel, "frame": n, "label": g})
                    n += 1
                    if elapsed >= args.countdown + args.seconds:
                        break
                vis = cv2.flip(frame, 1)
                h, w = vis.shape[:2]
                cv2.rectangle(
                    vis, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (128, 128, 128), 1
                )
                msg = "KAYIT" if recording else f"hazirlan {args.countdown - elapsed:.0f}"
                put_lines(vis, [f"{g}: {HINTS[g]}", msg, "q: iptal"])
                if recording:
                    cv2.circle(vis, (w - 20, 20), 8, (0, 0, 255), -1)
                cv2.imshow("HandCtrl - veri kaydi", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return 1
            writer.release()
            print(f"{video_rel}: {n} kare")
    finally:
        src.release()
        cv2.destroyAllWindows()
        if rows:
            out = label_dir / f"{args.session}.csv"
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["video", "frame", "label"])
                w.writeheader()
                w.writerows(rows)
            print(f"Etiketler: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
