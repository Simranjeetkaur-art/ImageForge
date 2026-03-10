"""
Face Recognition Engine - InsightFace ArcFace pipeline.

Pipeline: Image → Detection → Alignment → Embedding (512-D)
CRITICAL: Each image may have multiple faces. Each gets own embedding.
Face embeddings go in a SEPARATE FAISS index from scene embeddings.
"""
import numpy as np
import cv2
from PIL import Image
from typing import List, Dict, Optional
import structlog

logger = structlog.get_logger()


class FaceEngine:
    """Detects faces and computes ArcFace embeddings."""

    def __init__(self, face_app):
        self.face_app = face_app

    def detect_and_embed(self, image: Image.Image) -> List[Dict]:
        """
        Detect faces and compute embeddings.

        Returns list of face dicts:
        {
            "face_index": int,
            "bbox": [x1, y1, x2, y2],
            "landmarks": [[x,y], ...],
            "embedding": np.ndarray (512,) float32 L2-normalized,
            "det_score": float,
            "age": Optional[int],
            "gender": Optional[str]  # "M" or "F"
        }
        """
        img_array = np.array(image)

        # Convert RGB to BGR for OpenCV/InsightFace
        if img_array.ndim == 3:
            if img_array.shape[2] == 4:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
            else:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        try:
            faces = self.face_app.get(img_array)
        except Exception as e:
            logger.error("Face detection failed", error=str(e))
            return []

        results = []
        for idx, face in enumerate(faces):
            embedding = face.embedding.astype("float32")
            # InsightFace normalizes embeddings, but ensure it
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            # Get landmarks (prefer 106-point, fall back to 5-point)
            if hasattr(face, "landmark_2d_106") and face.landmark_2d_106 is not None:
                landmarks = face.landmark_2d_106.tolist()
            elif hasattr(face, "kps") and face.kps is not None:
                landmarks = face.kps.tolist()
            else:
                landmarks = None

            results.append({
                "face_index": idx,
                "bbox": face.bbox.tolist(),
                "landmarks": landmarks,
                "embedding": embedding,
                "det_score": float(face.det_score),
                "age": int(face.age) if hasattr(face, "age") and face.age is not None else None,
                "gender": ("M" if face.gender == 1 else "F")
                    if hasattr(face, "gender") and face.gender is not None else None,
            })

        return results

    def embed_face_region(self, image: Image.Image, bbox: List[float]) -> Optional[np.ndarray]:
        """Extract and embed a specific face region given a bounding box."""
        x1, y1, x2, y2 = [int(c) for c in bbox]
        cropped = image.crop((x1, y1, x2, y2))
        faces = self.detect_and_embed(cropped)
        if faces:
            return faces[0]["embedding"]
        return None
