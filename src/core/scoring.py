"""
Ensemble Scoring - Weighted combination of multi-model similarity scores.
"""
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Dict
import structlog

logger = structlog.get_logger()


class MatchConfidence(str, Enum):
    DEFINITE = "DEFINITE"
    PROBABLE = "PROBABLE"
    POSSIBLE = "POSSIBLE"
    NO_MATCH = "NO_MATCH"


@dataclass
class MatchResult:
    image_id: int
    final_score: float
    confidence: MatchConfidence
    face_score: Optional[float]
    clip_score: Optional[float]
    dinov2_score: Optional[float]
    siglip2_score: Optional[float]
    face_bbox: Optional[List[float]] = None


class EnsembleScorer:
    """Combines scores from multiple models with configurable weights."""

    WEIGHTS_WITH_FACE = {
        "face": 0.40, "clip": 0.15, "dinov2": 0.25, "siglip2": 0.20
    }
    WEIGHTS_NO_FACE = {
        "clip": 0.30, "dinov2": 0.35, "siglip2": 0.35
    }

    def __init__(self):
        from src.config import get_settings
        s = get_settings()
        self.thresholds = {
            "DEFINITE": s.definite_threshold,
            "PROBABLE": s.probable_threshold,
            "POSSIBLE": s.possible_threshold,
        }
        self.face_instant_match = s.face_instant_match

    def score(
        self,
        face_results: Optional[Dict[int, float]],
        clip_results: Dict[int, float],
        dinov2_results: Dict[int, float],
        siglip2_results: Dict[int, float],
        has_face: bool,
    ) -> List[MatchResult]:
        """
        Compute ensemble scores for all candidate images.
        Returns sorted list of MatchResult (highest score first).
        """
        all_ids = (
            set(clip_results.keys())
            | set(dinov2_results.keys())
            | set(siglip2_results.keys())
        )
        if face_results:
            all_ids |= set(face_results.keys())

        weights = self.WEIGHTS_WITH_FACE if has_face else self.WEIGHTS_NO_FACE
        results = []

        for img_id in all_ids:
            face_s = face_results.get(img_id, 0.0) if face_results else None
            clip_s = clip_results.get(img_id, 0.0)
            dinov2_s = dinov2_results.get(img_id, 0.0)
            siglip2_s = siglip2_results.get(img_id, 0.0)

            # Instant match on strong face similarity
            if face_s is not None and face_s >= self.face_instant_match:
                final = max(float(face_s), 0.75)
                confidence = MatchConfidence.DEFINITE
            else:
                if has_face:
                    final = (
                        weights["face"] * (face_s or 0.0)
                        + weights["clip"] * clip_s
                        + weights["dinov2"] * dinov2_s
                        + weights["siglip2"] * siglip2_s
                    )
                else:
                    final = (
                        weights["clip"] * clip_s
                        + weights["dinov2"] * dinov2_s
                        + weights["siglip2"] * siglip2_s
                    )

                if final >= self.thresholds["DEFINITE"]:
                    confidence = MatchConfidence.DEFINITE
                elif final >= self.thresholds["PROBABLE"]:
                    confidence = MatchConfidence.PROBABLE
                elif final >= self.thresholds["POSSIBLE"]:
                    confidence = MatchConfidence.POSSIBLE
                else:
                    confidence = MatchConfidence.NO_MATCH

            results.append(
                MatchResult(
                    image_id=img_id,
                    final_score=round(final, 4),
                    confidence=confidence,
                    face_score=round(face_s, 4) if face_s is not None else None,
                    clip_score=round(clip_s, 4),
                    dinov2_score=round(dinov2_s, 4),
                    siglip2_score=round(siglip2_s, 4),
                )
            )

        results.sort(key=lambda r: r.final_score, reverse=True)
        return results
