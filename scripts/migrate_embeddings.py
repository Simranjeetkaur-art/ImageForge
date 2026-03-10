"""
Re-embed all images when switching or upgrading models.
Useful after updating model weights or adding a new model.

Usage:
    python scripts/migrate_embeddings.py --model clip
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import io
import time
import numpy as np
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from src.config import get_settings
from src.models.image import Image as ImageModel
from src.models.embedding import Embedding
from src.infrastructure.storage import get_storage
from src.infrastructure.model_registry import ModelRegistry
from src.core.embedding_engine import EmbeddingEngine
from src.utils.vector_utils import serialize_vector

settings = get_settings()
BATCH_SIZE = 32


def migrate(model_name: str):
    print(f"Migrating embeddings for model: {model_name}")

    sync_url = settings.database_url.replace("postgresql+asyncpg://", "postgresql+psycopg2://")
    engine = create_engine(sync_url)
    Session = sessionmaker(bind=engine)
    db = Session()
    storage = get_storage()

    registry = ModelRegistry.get_instance()
    registry.load_all()
    embedder = EmbeddingEngine(registry)

    embed_fn = {
        "clip": embedder.embed_clip,
        "dinov2": embedder.embed_dinov2,
        "siglip2": embedder.embed_siglip2,
    }.get(model_name)

    if embed_fn is None:
        print(f"Unknown model: {model_name}")
        return

    images = db.query(ImageModel).filter(ImageModel.status == "indexed").all()
    print(f"Found {len(images)} indexed images")

    processed = 0
    start = time.time()

    for i in range(0, len(images), BATCH_SIZE):
        batch = images[i:i + BATCH_SIZE]
        pil_images = []
        valid_images = []

        for img_record in batch:
            try:
                img_bytes = storage.download_file(img_record.storage_path)
                pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                pil_images.append(pil)
                valid_images.append(img_record)
            except Exception as e:
                print(f"  Skip image {img_record.id}: {e}")

        if not pil_images:
            continue

        embeddings = embed_fn(pil_images)

        for img_record, emb in zip(valid_images, embeddings):
            existing = db.query(Embedding).filter(
                Embedding.image_id == img_record.id,
                Embedding.model_type == model_name,
            ).first()

            if existing:
                existing.vector = serialize_vector(emb)
                existing.dimension = len(emb)
            else:
                db.add(Embedding(
                    image_id=img_record.id,
                    model_type=model_name,
                    vector=serialize_vector(emb),
                    dimension=len(emb),
                ))

        db.commit()
        processed += len(valid_images)
        elapsed = time.time() - start
        rate = processed / elapsed
        print(f"  Processed {processed}/{len(images)} ({rate:.1f} imgs/sec)")

    print(f"\nMigration complete: {processed} embeddings updated")
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["clip", "dinov2", "siglip2"])
    args = parser.parse_args()
    migrate(args.model)
