# ImageForge

Production-grade image comparison and face recognition API. Serves 500+ concurrent users, comparing input images against a corpus of 10,000+ reference images using a multi-model ensemble approach.

## Architecture

| Layer                      | Technology                      |
| -------------------------- | ------------------------------- |
| API Framework              | FastAPI + Uvicorn + Gunicorn    |
| Task Queue                 | Celery + Redis                  |
| Face Detection/Recognition | InsightFace ArcFace (buffalo_l) |
| Semantic Similarity        | OpenCLIP ViT-B/32 (512-D)       |
| Visual Similarity          | DINOv2 ViT-B/14 (768-D)         |
| Balanced Similarity        | SigLIP 2 ViT-B/16 (768-D)       |
| Vector Search              | FAISS IVFFlat (4 indexes)       |
| Database                   | PostgreSQL 16                   |
| Cache / Broker             | Redis 7                         |
| Object Storage             | MinIO / AWS S3                  |

## Quick Start

### Prerequisites

- Docker + Docker Compose
- (Optional) NVIDIA GPU + NVIDIA Container Toolkit

### CPU Mode

```bash
git clone <repo>
cd imageforge
cp .env.example .env
# Edit .env with your secrets

docker-compose up -d

# Seed initial admin user
docker-compose exec api python scripts/seed_database.py
```

### GPU Mode

```bash
docker-compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

### Local Development

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Start dependencies
docker-compose up -d postgres redis minio

# Run API
uvicorn src.main:app --reload --port 8000

# Run worker (separate terminal)
celery -A src.workers.celery_app worker --loglevel=info
```

## API Endpoints

### Search

```bash
# Multi-model ensemble search
POST /api/v1/search/similar
  -F file=@photo.jpg
  -F top_k=20
  -F threshold=0.40
  -F models=clip,dinov2,siglip2

# Face-only search
POST /api/v1/search/face
  -F file=@photo.jpg
  -F top_k=20
```

### Compare

```bash
# Compare two uploaded files
POST /api/v1/compare
  -F image_a=@photo1.jpg
  -F image_b=@photo2.jpg

# Compare by stored image IDs
POST /api/v1/compare
  -F image_a_id=123
  -F image_b_id=456
```

### Images

```bash
# Upload image for indexing
POST /api/v1/images/upload
  -F file=@image.jpg

# Get image metadata
GET /api/v1/images/{id}

# List images
GET /api/v1/images/?page=1&per_page=20
```

### Index Management

```bash
# Trigger full index rebuild
POST /api/v1/index/rebuild

# Get index stats
GET /api/v1/index/stats
```

### Health

```bash
GET /api/v1/health    # Full health check
GET /api/v1/ready     # Kubernetes readiness probe
GET /metrics          # Prometheus metrics
```

## Response Format

```json
{
  "request_id": "uuid",
  "total_matches": 47,
  "results": [
    {
      "image_id": 6789,
      "final_score": 0.8234,
      "confidence": "DEFINITE",
      "scores": {
        "face": 0.92,
        "clip": 0.71,
        "dinov2": 0.84,
        "siglip2": 0.79
      },
      "thumbnail_url": "https://..."
    }
  ],
  "pagination": {
    "page": 1,
    "per_page": 20,
    "total_pages": 3,
    "total_items": 47
  },
  "processing_time_ms": 142,
  "models_used": ["face", "clip", "dinov2", "siglip2"]
}
```

## Ensemble Scoring

| Condition     | face | dinov2 | siglip2 | clip |
| ------------- | ---- | ------ | ------- | ---- |
| Face detected | 0.40 | 0.25   | 0.20    | 0.15 |
| No face       | —    | 0.35   | 0.35    | 0.30 |

**Confidence tiers:**

- `DEFINITE`: final_score ≥ 0.75 **or** face_score ≥ 0.60
- `PROBABLE`: ≥ 0.55
- `POSSIBLE`: ≥ 0.40
- `NO_MATCH`: < 0.40

## Scripts

```bash
# Build FAISS indexes from existing DB embeddings
python scripts/build_initial_index.py

# Create admin user + API key
python scripts/seed_database.py

# Benchmark model speeds
python scripts/benchmark_models.py --n-images 100

# Re-embed all images for a model (after model upgrade)
python scripts/migrate_embeddings.py --model dinov2
```

## Testing

```bash
# Unit tests
pytest tests/unit/ -v

# Integration tests (requires running stack)
pytest tests/integration/ -v

# Load test: 500 concurrent users
locust -f tests/load/locustfile.py \
  --host=http://localhost:80 \
  --users 500 --spawn-rate 50 --run-time 5m
```

## Performance Targets

| Metric                       | Target   |
| ---------------------------- | -------- |
| Search latency p95           | < 200ms  |
| FAISS search (10K vectors)   | < 5ms    |
| Face detection + embed (GPU) | < 100ms  |
| Concurrent users             | 500+     |
| Index rebuild (10K images)   | < 10 min |
| Image upload → searchable    | < 30 sec |

## Environment Variables

See [.env.example](.env.example) for all configuration options.

Key variables:

- `DATABASE_URL` — PostgreSQL connection string
- `REDIS_URL` — Redis connection string
- `S3_ENDPOINT` / `S3_ACCESS_KEY` / `S3_SECRET_KEY` — MinIO/S3 credentials
- `API_SECRET_KEY` — JWT signing key (change in production!)
- `FAISS_INDEX_DIR` — Where FAISS indexes are persisted
- `MODEL_CACHE_DIR` — Where ML model weights are cached

## Authentication

Two methods supported:

1. **JWT Bearer token**: `Authorization: Bearer <token>`
2. **API Key header**: `X-API-Key: <key>`

Generate a user + API key: `python scripts/seed_database.py`

## Directory Structure

```
imageforge/
├── src/
│   ├── main.py                  # FastAPI app entry point
│   ├── config.py                # Pydantic Settings
│   ├── dependencies.py          # FastAPI DI
│   ├── api/v1/                  # Route handlers
│   ├── core/                    # Business logic (framework-agnostic)
│   │   ├── embedding_engine.py  # CLIP + DINOv2 + SigLIP2
│   │   ├── face_engine.py       # InsightFace ArcFace
│   │   ├── search_engine.py     # Multi-model search orchestrator
│   │   └── scoring.py           # Ensemble scorer
│   ├── infrastructure/
│   │   ├── model_registry.py    # Singleton model loader
│   │   ├── faiss_store.py       # FAISS index manager
│   │   ├── database.py          # Async SQLAlchemy
│   │   ├── redis_client.py      # Redis pool
│   │   └── storage.py           # S3/MinIO client
│   ├── models/                  # SQLAlchemy ORM models
│   ├── schemas/                 # Pydantic request/response models
│   └── workers/                 # Celery tasks (GPU-bound)
├── tests/
│   ├── unit/                    # Unit tests
│   ├── integration/             # Integration tests
│   └── load/locustfile.py       # Locust load test
├── scripts/                     # Ops scripts
├── alembic/                     # DB migrations
├── nginx/nginx.conf             # Reverse proxy config
├── docker-compose.yml
├── docker-compose.gpu.yml
├── Dockerfile.api
└── Dockerfile.worker
```
