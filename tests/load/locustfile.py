"""
Locust load test - targets 500 concurrent users.

Run with:
    locust -f tests/load/locustfile.py --host=http://localhost:80
    --users 500 --spawn-rate 50 --run-time 5m

Performance targets:
- Search p95 < 200ms
- 500 concurrent users
- < 1% error rate
"""
import io
import random
from PIL import Image
from locust import HttpUser, task, between, events
import numpy as np


def generate_test_image(width=224, height=224) -> bytes:
    """Generate a random test image."""
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class ImageForgeUser(HttpUser):
    """Simulates a typical ImageForge API user."""
    wait_time = between(0.5, 2.0)  # 0.5-2s between requests

    def on_start(self):
        """Set up authentication."""
        self.api_key = "test-api-key"
        self.headers = {"X-API-Key": self.api_key}
        self.test_image = generate_test_image()

    @task(5)
    def search_similar(self):
        """Most common operation: search for similar images."""
        self.client.post(
            "/api/v1/search/similar",
            files={"file": ("test.jpg", io.BytesIO(self.test_image), "image/jpeg")},
            params={"top_k": 20, "threshold": 0.4},
            headers=self.headers,
            name="/api/v1/search/similar",
        )

    @task(2)
    def search_face(self):
        """Face-specific search."""
        self.client.post(
            "/api/v1/search/face",
            files={"file": ("test.jpg", io.BytesIO(self.test_image), "image/jpeg")},
            params={"top_k": 10},
            headers=self.headers,
            name="/api/v1/search/face",
        )

    @task(1)
    def upload_image(self):
        """Image upload (rate-limited)."""
        new_image = generate_test_image(
            random.randint(100, 512),
            random.randint(100, 512),
        )
        self.client.post(
            "/api/v1/images/upload",
            files={"file": ("upload.jpg", io.BytesIO(new_image), "image/jpeg")},
            headers=self.headers,
            name="/api/v1/images/upload",
        )

    @task(1)
    def health_check(self):
        self.client.get("/api/v1/health", name="/api/v1/health")


@events.quitting.add_listener
def on_quitting(environment, **kwargs):
    """Print summary on test completion."""
    if environment.stats.total.fail_ratio > 0.01:
        print(f"FAIL: Error rate {environment.stats.total.fail_ratio:.1%} > 1%")
    p95 = environment.stats.total.get_response_time_percentile(0.95)
    if p95 and p95 > 200:
        print(f"WARN: p95 latency {p95:.0f}ms exceeds 200ms target")
    else:
        print(f"OK: p95 latency {p95:.0f}ms" if p95 else "No stats")
