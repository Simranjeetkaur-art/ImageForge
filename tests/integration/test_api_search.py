"""Integration tests for search endpoints."""
import pytest
import io
from PIL import Image
from unittest.mock import MagicMock, patch
import numpy as np


def make_test_image_bytes() -> bytes:
    img = Image.new("RGB", (224, 224), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestSearchEndpoints:
    """Basic smoke tests for search API."""

    def test_health_endpoint_exists(self):
        """Health endpoint should always be reachable."""
        # This is a structural test - actual running requires full stack
        from src.api.v1.health import router
        routes = [r.path for r in router.routes]
        assert "/health" in routes

    def test_search_similar_route_exists(self):
        from src.api.v1.search import router
        routes = [r.path for r in router.routes]
        assert "/search/similar" in routes

    def test_search_face_route_exists(self):
        from src.api.v1.search import router
        routes = [r.path for r in router.routes]
        assert "/search/face" in routes

    def test_compare_route_exists(self):
        from src.api.v1.compare import router
        routes = [r.path for r in router.routes]
        assert "/" in routes
