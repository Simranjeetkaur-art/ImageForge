import faiss
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import threading
import json
import structlog

logger = structlog.get_logger()


class FAISSSearchEngine:
    """Thread-safe FAISS index manager with persistence."""

    MODEL_DIMS = {
        "clip": 512,
        "dinov2": 768,
        "siglip2": 768,
        "face": 512,
    }

    def __init__(self, index_dir: str):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._indexes: Dict[str, faiss.Index] = {}
        self._id_maps: Dict[str, Dict[int, int]] = {}  # faiss_idx -> image_id
        self._write_lock = threading.Lock()

    def load_all(self) -> None:
        """Load all persisted indexes on startup."""
        for model_name in self.MODEL_DIMS:
            index_path = self.index_dir / f"{model_name}.index"
            ids_path = self.index_dir / f"{model_name}_ids.json"
            if index_path.exists() and ids_path.exists():
                try:
                    index = faiss.read_index(str(index_path))
                    with open(ids_path) as f:
                        raw = json.load(f)
                    # JSON keys are strings, convert back to int
                    self._id_maps[model_name] = {int(k): v for k, v in raw.items()}
                    self._indexes[model_name] = index
                    logger.info(
                        "Loaded FAISS index",
                        model=model_name,
                        size=index.ntotal,
                    )
                except Exception as e:
                    logger.error("Failed to load index", model=model_name, error=str(e))

    def build_index(
        self,
        model_name: str,
        embeddings: np.ndarray,
        image_ids: List[int],
        use_ivf: bool = True,
    ) -> None:
        """Build or rebuild a FAISS index for a model."""
        if len(embeddings) == 0:
            logger.warning("No embeddings to index", model=model_name)
            return

        dim = embeddings.shape[1]
        n = embeddings.shape[0]

        # Ensure float32 and L2-normalized
        embeddings = embeddings.astype("float32")
        faiss.normalize_L2(embeddings)

        if use_ivf and n >= 4096:
            nlist = min(int(np.sqrt(n)), 256)
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings)
            index.nprobe = min(max(nlist // 4, 8), 64)
        else:
            index = faiss.IndexFlatIP(dim)

        index.add(embeddings)

        id_map = {i: img_id for i, img_id in enumerate(image_ids)}

        with self._write_lock:
            self._indexes[model_name] = index
            self._id_maps[model_name] = id_map

        self._persist(model_name)
        logger.info("Built FAISS index", model=model_name, n_vectors=n, dim=dim)

    def add_vectors(
        self,
        model_name: str,
        embeddings: np.ndarray,
        image_ids: List[int],
    ) -> None:
        """Add new vectors to existing index."""
        if model_name not in self._indexes:
            self.build_index(model_name, embeddings, image_ids)
            return

        embeddings = embeddings.astype("float32")
        faiss.normalize_L2(embeddings)

        with self._write_lock:
            index = self._indexes[model_name]
            start_idx = index.ntotal
            index.add(embeddings)
            for i, img_id in enumerate(image_ids):
                self._id_maps[model_name][start_idx + i] = img_id

        self._persist(model_name)

    def search(
        self,
        model_name: str,
        query_embedding: np.ndarray,
        top_k: int = 50,
    ) -> List[Tuple[int, float]]:
        """
        Search for similar vectors. Returns [(image_id, score), ...].
        query_embedding shape: (D,) or (1, D)
        """
        if model_name not in self._indexes:
            return []

        index = self._indexes[model_name]
        if index.ntotal == 0:
            return []

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        query_embedding = query_embedding.astype("float32")
        faiss.normalize_L2(query_embedding)

        k = min(top_k, index.ntotal)
        scores, indices = index.search(query_embedding, k)

        id_map = self._id_maps[model_name]
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                img_id = id_map.get(int(idx))
                if img_id is not None:
                    results.append((img_id, float(score)))

        return results

    def get_stats(self) -> Dict[str, Dict]:
        stats = {}
        for model_name, index in self._indexes.items():
            stats[model_name] = {
                "total_vectors": index.ntotal,
                "dimension": self.MODEL_DIMS.get(model_name),
                "index_type": type(index).__name__,
            }
        return stats

    def _persist(self, model_name: str) -> None:
        index = self._indexes[model_name]
        faiss.write_index(index, str(self.index_dir / f"{model_name}.index"))
        with open(self.index_dir / f"{model_name}_ids.json", "w") as f:
            json.dump(self._id_maps[model_name], f)


_faiss_engine: Optional[FAISSSearchEngine] = None


def get_faiss_engine() -> FAISSSearchEngine:
    global _faiss_engine
    if _faiss_engine is None:
        from src.config import get_settings
        settings = get_settings()
        _faiss_engine = FAISSSearchEngine(settings.faiss_index_dir)
    return _faiss_engine
