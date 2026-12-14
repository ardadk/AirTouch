"""Ana döngü: yakalama → boru hattı → hareket → kontrol → arayüz."""

from __future__ import annotations

import time

import cv2
import numpy as np

from handctrl import visualize
from handctrl.background import BackgroundSubtractor, FaceMasker
from handctrl.calibration import calibrate_interactive, load_hist
from handctrl.capture import FPSCounter, FrameSource
from handctrl.config import Config, resolve_path
from handctrl.contour import find_hand_contour
from handctrl.controller import CLICK_ACTIONS, Controller
from handctrl.features import extract_features
from handctrl.gestures import GestureFilter, classify
from handctrl.landmarks import PALM_POINTS, LandmarkPipeline
from handctrl.morphology import clean_mask
from handctrl.preprocess import apply_roi, preprocess
from handctrl.segmentation import segment
from handctrl.tracking import CursorTracker
from handctrl.types import EventType, FrameResult, Gesture
from handctrl.visualize import draw_overlay, mosaic

WINDOW = "HandCtrl"
DEBUG_WINDOW = "HandCtrl - ara adimlar"


class Pipeline:
    """Bir kareyi el özniteliklerine kadar işler; ara adımları ve süreleri kaydeder.

    Durum yalnızca isteğe bağlı arka plan modeli ve yüz tespit önbelleğindedir.
    """

    def __init__(self, cfg: Config, hist: np.ndarray | None = None) -> None:
        self.cfg = cfg
        self.hist = hist
        if cfg.segmentation.method == "backproject" and hist is None:
            self.hist = load_hist(cfg.calibration.hist_file)
            if self.hist is None:
                print("Uyarı: kalibrasyon histogramı yok, YCrCb eşiklemeye dönülüyor (--calibrate)")
        self.bg = BackgroundSubtractor(cfg.background) if cfg.background.enabled else None
        self.face = FaceMasker(cfg.background) if cfg.background.face_mask else None

    def process(self, frame: np.ndarray) -> FrameResult:
        cfg = self.cfg
        t: dict[str, float] = {}
        steps: dict[str, np.ndarray] = {}
        t0 = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t0
            now = time.perf_counter()
            t[name] = (now - t0) * 1000
            t0 = now

        steps["girdi"] = frame
        img, roi = preprocess(frame, cfg.preprocess, cfg.capture.width, cfg.capture.height)
        steps["bulaniklastirma"] = img
        lap("onisleme")

        mask, seg_dbg = segment(img, cfg.segmentation, self.hist)
        steps.update(seg_dbg)
        steps["ten_maskesi"] = mask
        mask = apply_roi(mask, roi)
        steps["roi"] = mask
        lap("segmentasyon")

        face_boxes = []
        if self.face is not None:
            mask, face_boxes = self.face.apply(img, mask)
        if self.bg is not None:
            fg = self.bg.apply(img)
            steps["hareket_maskesi"] = fg
            mask = cv2.bitwise_and(mask, fg) if self.bg.ready else np.zeros_like(mask)
        if self.face is not None or self.bg is not None:
            steps["yuz_ve_arka_plan"] = mask
        lap("arka_plan")

        mask, morph_dbg = clean_mask(mask, cfg.morphology)
        steps.update(morph_dbg)
        lap("morfoloji")

        hc = find_hand_contour(mask, cfg.contour) if mask.any() else None
        lap("kontur")
        feats = extract_features(hc, cfg.features) if hc is not None else None
        lap("oznitelik")

        result = FrameResult(img, mask, roi, hc, feats, steps, t, face_boxes)
        steps["sonuc"] = draw_overlay(result)
        return result


def _status_lines(
    result: FrameResult, raw: Gesture, stable: Gesture, fps: float, ms: float, ctrl: Controller
) -> list[str]:
    f = result.features
    lines = [
        f"FPS {fps:4.1f}  islem {ms:4.1f} ms",
        f"Hareket: {stable.value}  (ham: {raw.value})",
        f"Kontrol: {'KAPALI (dry-run)' if ctrl.dry_run else 'ACIK'}  [c]",
    ]
    if result.pinch is not None:
        lines.append(f"Parmak {f.finger_count}  cimdik {result.pinch:.2f}")
    elif f is not None:
        lines.append(f"Parmak {f.finger_count}  solidity {f.solidity:.2f}  oran {f.far_ratio:.2f}")
    return lines


def run(
    cfg: Config, *, debug: bool = False, save_steps: bool = False, calibrate: bool = False
) -> int:
    """Etkileşimli uygulama. Tuşlar: q/ESC çıkış, c kontrol, d adımlar, s kaydet, b arka plan."""
    c = cfg.capture
    landmark = cfg.tracker == "landmark"
    if landmark:
        pipeline = LandmarkPipeline(cfg)  # model eksikse kamera açılmadan hata ver
        cfg.tracking = cfg.landmark.tracking
        cfg.controller.actions = cfg.landmark.actions
        window, votes = cfg.landmark.window, cfg.landmark.min_votes
    else:
        window, votes = cfg.gestures.window, cfg.gestures.min_votes
    source = FrameSource(c.source, c.width, c.height, c.mirror, c.fps, c.threaded)
    hist = None
    if calibrate:
        hist = calibrate_interactive(source, cfg)
        if hist is None:
            print("Kalibrasyon iptal edildi.")
            source.release()
            return 1
        cfg.segmentation.method = "backproject"

    if not landmark:
        pipeline = Pipeline(cfg, hist)
    gfilter = GestureFilter(window, votes, cfg.landmark.confirm_ms if landmark else None)
    controller = Controller(cfg.controller)
    if source.is_live:  # video dosyasında gerçek zamanlı imleç gerekmez
        controller.start_motor(cfg.controller.motor_hz, cfg.controller.motor_gain)
    tracker = CursorTracker(cfg.tracking, (c.width, c.height), controller.screen_size)
    fps = FPSCounter()
    figures = resolve_path(cfg.visualize.figures_dir)
    auto_saved = False
    frame_no = 0
    toggle = ord(cfg.controller.toggle_key)
    print("Kontrol kapalı başlar (dry-run). Açmak için pencere odaktayken 'c'.")
    try:
        while True:
            frame = source.read()
            if frame is None:
                break
            t0 = time.perf_counter()
            result = pipeline.process(frame)
            raw = result.gesture if landmark else classify(result.features, cfg.gestures)
            now = time.monotonic()
            events = gfilter.update(raw, now)
            # POINT'ten tıka geçerken parmak kıvrılır ve imleç kayar: tık, el kapanmaya
            # başlamadan önceki konumda yapılır.
            click_at = None
            left_point = any(e.type is EventType.END and e.gesture is Gesture.POINT for e in events)
            if left_point and any(
                e.type is EventType.START
                and controller.action_for(e.gesture) in (*CLICK_ACTIONS, "press")
                for e in events
            ):
                click_at = tracker.rewind(now - cfg.tracking.click_rewind_ms / 1000)
            for e in events:  # canlı ayar için: geçişler ve o anki çimdik oranı
                if e.type is EventType.START:
                    pinch = f" cimdik={result.pinch:.2f}" if result.pinch is not None else ""
                    print(f"[{now:9.2f}] {e.gesture.value}{pinch}", flush=True)
            f = result.features
            cursor = None
            if landmark:
                # Tek çapa: POINT'te ve çimdikte (sürükleme) aynı boğum izlenir. Boğum çimdikte
                # kaymadığı için çimdiğe geçerken imleç dondurulmaz (yüksek çimdik eşiğinde
                # ham PINCH kareleri sıktır, dondurmak takılma yapıyordu). Yalnızca tık
                # hareketlerine (ör. sağ tık) geçerken dondurulur.
                stable_act = controller.action_for(gfilter.current)
                to_click = (
                    raw is not gfilter.current and controller.action_for(raw) in CLICK_ACTIONS
                )
                if result.pointer is not None and stable_act in ("move", "press") and not to_click:
                    cursor = tracker.update(result.pointer, "tip", now)
            elif f is not None:
                if gfilter.current is Gesture.POINT:
                    if raw is Gesture.POINT:  # el başka harekete dönüyorsa imleci dondur
                        cursor = tracker.update(f.fingertip, "tip", now)
                else:
                    cursor = tracker.update(f.centroid, "centroid", now)
            tip_y = f.fingertip[1] if f else None
            if landmark and result.landmarks is not None and cfg.landmark.scroll_anchor == "palm":
                tip_y = float(result.landmarks[PALM_POINTS, 1].mean())  # bilek/avuç hareketi
            # Avuç savurma: ham etiket de sayılır (hızlı harekette kararlı etiket geç kalır)
            swiping = "swipe" in (
                controller.action_for(raw),
                controller.action_for(gfilter.current),
            )
            hand_x = float(f.centroid[0]) if f and swiping else None
            controller.step(gfilter.current, events, cursor, tip_y, now, click_at, hand_x)
            if controller.just_reset:  # denetleyici kendini sıfırladı; izleyici de başa dönsün
                tracker.reset()
                if landmark:
                    pipeline.pinched = pipeline.pinky_pinched = False
            ms = (time.perf_counter() - t0) * 1000

            lines = _status_lines(result, raw, gfilter.current, fps.tick(), ms, controller)
            overlay = draw_overlay(result, lines)
            cv2.imshow(WINDOW, overlay)
            if debug:
                v = cfg.visualize
                cv2.imshow(DEBUG_WINDOW, mosaic(result.steps, v.tile_width, v.mosaic_cols))

            if save_steps and not auto_saved and f is not None:
                paths = visualize.save_steps(result.steps, figures, f"adim_{frame_no:05d}")
                print(f"{len(paths)} adım kaydedildi: {figures}")
                auto_saved = True

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == toggle:
                controller.toggle()
            elif key == ord("d"):
                debug = not debug
                if not debug:
                    cv2.destroyWindow(DEBUG_WINDOW)
            elif key == ord("s"):
                paths = visualize.save_steps(result.steps, figures, f"adim_{frame_no:05d}")
                print(f"{len(paths)} adım kaydedildi: {figures}")
            elif key == ord("b") and pipeline.bg is not None:
                pipeline.bg.reset()
                print("Arka plan modeli sıfırlandı.")
            frame_no += 1
    finally:
        controller.stop_motor()
        controller.release()
        source.release()
        if landmark:
            pipeline.close()
        cv2.destroyAllWindows()
    return 0
