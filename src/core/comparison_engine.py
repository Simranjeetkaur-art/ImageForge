"""
Comparison Engine - High-level orchestrator for image comparison workflows.
"""
from typing import Dict, List, Optional
from PIL import Image
import structlog
from src.core.search_engine import SearchEngine

logger = structlog.get_logger()


class ComparisonEngine:
    """Orchestrates the full comparison pipeline."""

    def __init__(self, search_engine: SearchEngine):
        self.search = search_engine

    async def compare(
        self,
        image_a: Image.Image,
        image_b: Image.Image,
    ) -> Dict:
        """Full 1:1 comparison between two images."""
        return self.search.compare_images(image_a, image_b)
