"""Unit tests for EnsembleScorer."""
import pytest
from src.core.scoring import EnsembleScorer, MatchConfidence


class TestEnsembleScorer:
    def setup_method(self):
        self.scorer = EnsembleScorer()

    def test_definite_match_via_face(self):
        """Strong face match → DEFINITE regardless of scene scores."""
        results = self.scorer.score(
            face_results={1: 0.85},
            clip_results={1: 0.3},
            dinov2_results={1: 0.3},
            siglip2_results={1: 0.3},
            has_face=True,
        )
        assert results[0].confidence == MatchConfidence.DEFINITE
        assert results[0].final_score >= 0.75

    def test_no_face_uses_scene_weights(self):
        """Without face, scene weights sum to 1.0."""
        weights = EnsembleScorer.WEIGHTS_NO_FACE
        assert abs(sum(weights.values()) - 1.0) < 1e-6

    def test_face_weights_sum_to_one(self):
        weights = EnsembleScorer.WEIGHTS_WITH_FACE
        assert abs(sum(weights.values()) - 1.0) < 1e-6

    def test_results_sorted_descending(self):
        results = self.scorer.score(
            face_results=None,
            clip_results={1: 0.9, 2: 0.5, 3: 0.7},
            dinov2_results={1: 0.8, 2: 0.4, 3: 0.6},
            siglip2_results={1: 0.85, 2: 0.45, 3: 0.65},
            has_face=False,
        )
        scores = [r.final_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_no_match_below_threshold(self):
        results = self.scorer.score(
            face_results=None,
            clip_results={1: 0.1},
            dinov2_results={1: 0.1},
            siglip2_results={1: 0.1},
            has_face=False,
        )
        assert results[0].confidence == MatchConfidence.NO_MATCH

    def test_empty_results(self):
        results = self.scorer.score(
            face_results=None,
            clip_results={},
            dinov2_results={},
            siglip2_results={},
            has_face=False,
        )
        assert results == []
