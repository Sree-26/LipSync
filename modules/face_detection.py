"""MediaPipe FaceMesh wrapper (legacy mp.solutions API, bundled model, works offline in 0.10.21)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import cv2, numpy as np
import mediapipe as mp


@dataclass
class FaceResult:
    landmarks: Optional[np.ndarray]   # (468,2) pixel coords, or None
    n_faces: int
    status: str                       # ok | no_face | multiple_faces


class FaceDetector:
    def __init__(self, max_faces: int = 2, static: bool = False):
        self._fm = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static, max_num_faces=max_faces, refine_landmarks=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def detect(self, frame_bgr: np.ndarray) -> FaceResult:
        h, w = frame_bgr.shape[:2]
        res = self._fm.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        faces = res.multi_face_landmarks or []
        if not faces:
            return FaceResult(None, 0, "no_face")
        pts = [np.array([[p.x * w, p.y * h] for p in f.landmark], np.float32) for f in faces]
        areas = [(np.ptp(p[:, 0]) * np.ptp(p[:, 1])) for p in pts]
        best = pts[int(np.argmax(areas))]        # largest face = main speaker
        return FaceResult(best, len(faces), "ok" if len(faces) == 1 else "multiple_faces")

    def close(self):
        self._fm.close()
