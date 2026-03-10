"""
Search Engine - Orchestrates multi-model FAISS search and result merging.
"""
from typing import List, Dict, Optional, Tuple
import numpy as np
from PIL import Image
import structlog
from src.core.scoring import EnsembleScorer, MatchResult

logger = structlog.get_logger()


class SearchEngine:
    """Orchestrates similarity search across multiple FAISS indexes."""

    def __init__(self, faiss_engine, embedding_engine, face_engine):
        self.faiss = faiss_engine
        self.embedder = embedding_engine
        self.face_eng = face_engine
        self.scorer = EnsembleScorer()

    def search_similar(
        self,
        image: Image.Image,
        top_k: int = 50,
        models: Optional[List[str]] = None,
        threshold: float = 0.40,
    ) -> List[MatchResult]:
        """
        Full ensemble search: face + CLIP + DINOv2 + SigLIP2.
        Returns top_k results above threshold, sorted by score.
        """
        if models is None:
            models = ["clip", "dinov2", "siglip2"]

        # Face detection
        faces = self.face_eng.detect_and_embed(image)
        has_face = len(faces) > 0

        # Scene embeddings
        clip_results: Dict[int, float] = {}
        dinov2_results: Dict[int, float] = {}
        siglip2_results: Dict[int, float] = {}
        face_results: Optional[Dict[int, float]] = None

        if "clip" in models:
            emb = self.embedder.embed_clip([image])[0]
            clip_results = dict(self.faiss.search("clip", emb, top_k=top_k * 2))

        if "dinov2" in models:
            emb = self.embedder.embed_dinov2([image])[0]
            dinov2_results = dict(self.faiss.search("dinov2", emb, top_k=top_k * 2))

        if "siglip2" in models:
            emb = self.embedder.embed_siglip2([image])[0]
            siglip2_results = dict(self.faiss.search("siglip2", emb, top_k=top_k * 2))

        # Face search - use best face embedding (highest det_score)
        if has_face:
            best_face = max(faces, key=lambda f: f["det_score"])
            face_emb = best_face["embedding"]
            face_matches = self.faiss.search("face", face_emb, top_k=top_k * 2)
            face_results = dict(face_matches)

        # Ensemble scoring
        results = self.scorer.score(
            face_results=face_results,
            clip_results=clip_results,
            dinov2_results=dinov2_results,
            siglip2_results=siglip2_results,
            has_face=has_face,
        )

        # Filter by threshold and limit to top_k
        filtered = [r for r in results if r.final_score >= threshold]
        return filtered[:top_k]

    def search_face(
        self,
        image: Image.Image,
        top_k: int = 20,
        threshold: float = 0.40,
    ) -> Tuple[List[Dict], List[Tuple[int, float]]]:
        """
        Face-only search. Returns (detected_faces, [(image_id, score), ...]).
        Raises ValueError if no face detected.
        """
        faces = self.face_eng.detect_and_embed(image)
        if not faces:
            raise ValueError("No face detected in query image")

        all_matches: Dict[int, float] = {}
        for face in faces:
            matches = self.faiss.search("face", face["embedding"], top_k=top_k)
            for img_id, score in matches:
                if img_id not in all_matches or score > all_matches[img_id]:
                    all_matches[img_id] = score

        sorted_matches = sorted(all_matches.items(), key=lambda x: x[1], reverse=True)
        filtered = [(img_id, score) for img_id, score in sorted_matches if score >= threshold]

        return faces, filtered[:top_k]

    def compare_images(
        self,
        image_a: Image.Image,
        image_b: Image.Image,
    ) -> Dict:
        """
        1:1 comparison between two images.
        Returns per-model similarity scores.
        """
        from src.utils.vector_utils import cosine_similarity

        scores = {}

        # CLIP
        clip_embs = self.embedder.embed_clip([image_a, image_b])
        scores["clip"] = round(cosine_similarity(clip_embs[0], clip_embs[1]), 4)

        # DINOv2
        dino_embs = self.embedder.embed_dinov2([image_a, image_b])
        scores["dinov2"] = round(cosine_similarity(dino_embs[0], dino_embs[1]), 4)

        # SigLIP2
        sig_embs = self.embedder.embed_siglip2([image_a, image_b])
        scores["siglip2"] = round(cosine_similarity(sig_embs[0], sig_embs[1]), 4)

        # Face
        faces_a = self.face_eng.detect_and_embed(image_a)
        faces_b = self.face_eng.detect_and_embed(image_b)
        if faces_a and faces_b:
            best_a = max(faces_a, key=lambda f: f["det_score"])
            best_b = max(faces_b, key=lambda f: f["det_score"])
            scores["face"] = round(
                cosine_similarity(best_a["embedding"], best_b["embedding"]), 4
            )
        else:
            scores["face"] = None

        # Ensemble score
        has_face = scores["face"] is not None
        scorer = EnsembleScorer()
        dummy_results = scorer.score(
            face_results={0: scores["face"]} if has_face else None,
            clip_results={0: scores["clip"]},
            dinov2_results={0: scores["dinov2"]},
            siglip2_results={0: scores["siglip2"]},
            has_face=has_face,
        )
        if dummy_results:
            ensemble_score = dummy_results[0].final_score
            confidence = dummy_results[0].confidence
        else:
            ensemble_score = 0.0
            confidence = "NO_MATCH"

        return {
            "scores": scores,
            "ensemble_score": ensemble_score,
            "confidence": confidence,
            "faces_detected_a": len(faces_a),
            "faces_detected_b": len(faces_b),
        }
