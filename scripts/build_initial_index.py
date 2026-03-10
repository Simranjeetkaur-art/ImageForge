"""
Build initial FAISS indexes from all existing DB embeddings.
Run this once after populating the database.

Usage:
    python scripts/build_initial_index.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import time
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from src.config import get_settings
from src.infrastructure.faiss_store import FAISSSearchEngine
from src.models.embedding import Embedding
from src.models.face import Face
from src.utils.vector_utils import deserialize_vector

settings = get_settings()


def main():
    sync_url = settings.database_url.replace("postgresql+asyncpg://", "postgresql+psycopg2://")
    engine = create_engine(sync_url)
    Session = sessionmaker(bind=engine)
    db = Session()

    faiss = FAISSSearchEngine(settings.faiss_index_dir)
    start = time.time()

    for model_name in ["clip", "dinov2", "siglip2"]:
        print(f"Building {model_name} index...")
        records = db.query(Embedding).filter(Embedding.model_type == model_name).all()

        if not records:
            print(f"  No records for {model_name}, skipping")
            continue

        embeddings = np.vstack([deserialize_vector(r.vector, r.dimension) for r in records])
        image_ids = [r.image_id for r in records]
        faiss.build_index(model_name, embeddings, image_ids)
        print(f"  Indexed {len(records)} vectors")

    print("Building face index...")
    face_records = db.query(Face).all()
    if face_records:
        face_embs = np.vstack([deserialize_vector(f.embedding, 512) for f in face_records])
        face_ids = [f.image_id for f in face_records]
        faiss.build_index("face", face_embs, face_ids)
        print(f"  Indexed {len(face_records)} faces")

    elapsed = time.time() - start
    print(f"\nIndex build complete in {elapsed:.1f}s")
    print("Stats:")
    for model, stats in faiss.get_stats().items():
        print(f"  {model}: {stats['total_vectors']} vectors")

    db.close()


if __name__ == "__main__":
    main()
