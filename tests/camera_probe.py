"""HARDWARE diagnostic: which camera index is which, and does MediaPipe see the right arm.

Opens cameras exactly as PerceptionThread does (cv2.VideoCapture(index), default
backend), so the index it reports is the one to put in CAMERA_INDEX /
--teleop.camera_index. Not part of the offline suite.

    python -m tests.camera_probe            # scan indices 0-4, save one frame each
    python -m tests.camera_probe --show 1   # live view of index 1 with pose overlay

Scan: prints open/read status, resolution and mean brightness per index (a mean
near 0 is a black frame, e.g. a closed laptop's built-in camera) and saves
outputs/camera_probe/index_<i>.jpg to look at.
Show: draws the pose landmarks and prints the right-arm visibility that
calibration needs (>= 0.5, landmarks 12 shoulder and 16 wrist). 'q' to quit.
"""
import argparse
import time
from pathlib import Path

import cv2

OUT = Path(__file__).resolve().parents[1] / "outputs" / "camera_probe"
VIS_THRESH = 0.5


def scan(max_index: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for i in range(max_index + 1):
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            print(f"index {i}: does not open")
            continue
        frame = None
        for _ in range(10):               # first frames are often dark while exposure settles
            ok, f = cap.read()
            if ok:
                frame = f
        cap.release()
        dt = time.perf_counter() - t0
        if frame is None:
            print(f"index {i}: opens but read fails ({dt:.1f} s)")
            continue
        h, w = frame.shape[:2]
        path = OUT / f"index_{i}.jpg"
        cv2.imwrite(str(path), frame)
        print(f"index {i}: {w}x{h}, mean brightness {frame.mean():5.1f}, saved {path} ({dt:.1f} s)")


def show(index: int) -> None:
    from perception.pose_detector import PoseDetector, draw_landmarks_on_image

    detector = PoseDetector(mode="video")
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"index {index} does not open")
    start = time.perf_counter()
    last_print = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("read failed")
            now = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(rgb, int((now - start) * 1000))
            annotated, _ = draw_landmarks_on_image(rgb, result)
            arm = detector.extract_arm(result)
            if arm is None:
                msg = "no person"
            else:
                vis = arm[2]
                msg = f"right-arm visibility {vis:.2f} ({'OK for calibration' if vis >= VIS_THRESH else 'too low'})"
            if now - last_print >= 0.5:
                last_print = now
                print(msg)
            bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            cv2.putText(bgr, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(f"camera_probe index {index}", bgr)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="camera index and pose visibility probe")
    ap.add_argument("--max-index", type=int, default=4)
    ap.add_argument("--show", type=int, default=None, help="live view of this index with pose overlay")
    a = ap.parse_args()
    if a.show is None:
        scan(a.max_index)
    else:
        show(a.show)
