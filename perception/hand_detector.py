"""MediaPipe hand-detection core (Tasks API).

Mirrors perception/pose_detector.py: one home for MediaPipe Hand Landmarker
setup, per-frame detection (IMAGE or VIDEO mode), immutable landmark extraction,
and drawing. Callers (such as perception/hand_probe.py) do not import mediapipe
directly.

Model file (not tracked in git):
    models/hand_landmarker.task

Verified official download URLs (Google MediaPipe Tasks, HTTP 200 checked):
    Latest float16:
        https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
    Pinned v1 float16:
        https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Handedness convention (MediaPipe Tasks Hand Landmarker):
    "Left" and "Right" correspond to the subject's actual hands on a
    non-mirrored camera image. Mirroring the input frame before inference
    inverts those labels, so callers should feed unflipped RGB frames.
"""
from __future__ import annotations

from collections import namedtuple
from pathlib import Path

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_styles, drawing_utils

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# MediaPipe 21-point hand landmark indices used by the probe.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
PINKY_MCP = 17
NUM_HAND_LANDMARKS = 21

_RUNNING_MODE = {
    "image": vision.RunningMode.IMAGE,
    "video": vision.RunningMode.VIDEO,
}

# Lightweight, immutable copies of MediaPipe's per-frame landmark objects
# (decoupled from any internal buffers recycled on the next detect() call).
HandLandmark = namedtuple("HandLandmark", ["x", "y", "z"])

# Per-hand detection payload:
#   image_landmarks: tuple of 21 HandLandmark (x, y normalised to [0, 1], z relative to wrist)
#   world_landmarks: tuple of 21 HandLandmark (metres, centred at hand geometric centre)
#   handedness:      "Left" or "Right" (subject's hand on non-mirrored input)
#   score:           float classification confidence in [0, 1]
HandDetection = namedtuple(
    "HandDetection",
    ["image_landmarks", "world_landmarks", "handedness", "score"],
)


def _copy_landmark(lm) -> HandLandmark:
    return HandLandmark(float(lm.x), float(lm.y), float(lm.z))


class HandDetector:
    """Owns a MediaPipe HandLandmarker.

    ``mode`` is ``"image"`` (still frames) or ``"video"`` (a stream; detection
    requires a strictly monotonic ``timestamp_ms``).
    """

    def __init__(
        self,
        mode: str = "image",
        model_path: Path | str = MODEL_PATH,
        *,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        if mode not in _RUNNING_MODE:
            raise ValueError(f"mode must be one of {list(_RUNNING_MODE)}, got {mode!r}")
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe hand model not found at {model_path}. "
                f"Download it from {MODEL_URL} and save it there."
            )
        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=_RUNNING_MODE[mode],
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)
        self._video = mode == "video"

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int | None = None):
        """Runs detection on an RGB uint8 frame.

        ``timestamp_ms`` (monotonic, milliseconds) is required in VIDEO mode
        and ignored in IMAGE mode. Returns the raw MediaPipe HandLandmarkerResult.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        if self._video:
            if timestamp_ms is None:
                raise ValueError("timestamp_ms is required when mode='video'")
            return self._detector.detect_for_video(mp_image, int(timestamp_ms))
        return self._detector.detect(mp_image)

    @staticmethod
    def extract_hands(detection_result) -> tuple[HandDetection, ...]:
        """Returns a tuple of immutable ``HandDetection`` objects, one per
        detected hand (empty tuple if no hand was detected)."""
        img_lists = detection_result.hand_landmarks or []
        world_lists = detection_result.hand_world_landmarks or []
        hand_lists = detection_result.handedness or []

        n = min(len(img_lists), len(world_lists), len(hand_lists))
        hands: list[HandDetection] = []
        for i in range(n):
            img_lms = tuple(_copy_landmark(lm) for lm in img_lists[i])
            world_lms = tuple(_copy_landmark(lm) for lm in world_lists[i])
            if len(img_lms) != NUM_HAND_LANDMARKS or len(world_lms) != NUM_HAND_LANDMARKS:
                continue
            top_cat = hand_lists[i][0] if hand_lists[i] else None
            label = str(top_cat.category_name) if top_cat is not None else "Unknown"
            score = float(top_cat.score) if top_cat is not None else 0.0
            hands.append(HandDetection(img_lms, world_lms, label, score))
        return tuple(hands)


def draw_hand_landmarks_on_image(rgb_image: np.ndarray, detection_result) -> np.ndarray:
    """Draws MediaPipe hand landmarks and connections onto a copy of ``rgb_image``."""
    annotated = np.copy(rgb_image)
    landmark_style = drawing_styles.get_default_hand_landmarks_style()
    connection_style = drawing_styles.get_default_hand_connections_style()

    for hand_landmarks in detection_result.hand_landmarks or []:
        drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=hand_landmarks,
            connections=vision.HandLandmarksConnections.HAND_CONNECTIONS,
            landmark_drawing_spec=landmark_style,
            connection_drawing_spec=connection_style,
        )
    return annotated
