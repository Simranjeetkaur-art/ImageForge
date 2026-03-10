"""
Benchmark CLIP vs DINOv2 vs SigLIP2 embedding speed and quality.

Usage:
    python scripts/benchmark_models.py --n-images 100
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import numpy as np
from PIL import Image
from src.infrastructure.model_registry import ModelRegistry
from src.core.embedding_engine import EmbeddingEngine


def generate_test_images(n: int):
    return [
        Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        for _ in range(n)
    ]


def benchmark(n_images=100, batch_size=16):
    print(f"Benchmarking with {n_images} images, batch_size={batch_size}")
    print("Loading models...")

    registry = ModelRegistry.get_instance()
    registry.load_all()
    engine = EmbeddingEngine(registry)

    images = generate_test_images(n_images)

    results = {}
    for model_name, fn in [
        ("CLIP", engine.embed_clip),
        ("DINOv2", engine.embed_dinov2),
        ("SigLIP2", engine.embed_siglip2),
    ]:
        print(f"\nBenchmarking {model_name}...")
        start = time.perf_counter()
        embs = fn(images)
        elapsed = time.perf_counter() - start

        ms_per_image = (elapsed / n_images) * 1000
        throughput = n_images / elapsed

        results[model_name] = {
            "total_ms": elapsed * 1000,
            "ms_per_image": ms_per_image,
            "throughput_imgs_per_sec": throughput,
            "embedding_dim": embs.shape[1],
        }

        print(f"  Total: {elapsed*1000:.0f}ms")
        print(f"  Per image: {ms_per_image:.1f}ms")
        print(f"  Throughput: {throughput:.1f} imgs/sec")
        print(f"  Embedding dim: {embs.shape[1]}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-images", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    benchmark(args.n_images, args.batch_size)
