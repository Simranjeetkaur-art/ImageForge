"""
Model Registry - Singleton pattern for ML model management.
CRITICAL: Models are loaded ONCE at startup, never per-request.
"""
import threading
from typing import Optional
import structlog

logger = structlog.get_logger()


class ModelRegistry:
    _instance: Optional["ModelRegistry"] = None
    _lock = threading.Lock()

    def __init__(self):
        self.device = "cpu"  # set in load_all()
        self._clip_model = None
        self._clip_preprocess = None
        self._dinov2_model = None
        self._dinov2_transform = None
        self._siglip_model = None
        self._siglip_processor = None
        self._face_app = None
        self._loaded = False

    @classmethod
    def get_instance(cls) -> "ModelRegistry":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def load_all(self) -> None:
        """Call ONCE at startup. Never in request handlers."""
        if self._loaded:
            return

        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading ML models", device=self.device)

        self._load_clip()
        self._load_dinov2()
        self._load_siglip2()
        self._load_insightface()
        self._loaded = True
        logger.info("All ML models loaded successfully")

    def _load_clip(self) -> None:
        import open_clip
        from src.config import get_settings
        import os
        settings = get_settings()
        os.makedirs(settings.model_cache_dir, exist_ok=True)

        logger.info("Loading OpenCLIP ViT-B/32...")
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k",
            cache_dir=settings.model_cache_dir,
        )
        self._clip_model = model.to(self.device).eval()
        self._clip_preprocess = preprocess
        logger.info("OpenCLIP loaded")

    def _load_dinov2(self) -> None:
        import torch
        from torchvision import transforms
        from src.config import get_settings
        import os
        settings = get_settings()

        logger.info("Loading DINOv2 ViT-B/14...")
        os.environ["TORCH_HOME"] = settings.model_cache_dir
        self._dinov2_model = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vitb14"
        ).to(self.device).eval()

        self._dinov2_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        logger.info("DINOv2 loaded")

    def _load_siglip2(self) -> None:
        from transformers import AutoModel, AutoProcessor
        from src.config import get_settings
        settings = get_settings()

        logger.info("Loading SigLIP 2...")
        self._siglip_processor = AutoProcessor.from_pretrained(
            "google/siglip2-base-patch16-224",
            cache_dir=settings.model_cache_dir,
        )
        self._siglip_model = AutoModel.from_pretrained(
            "google/siglip2-base-patch16-224",
            cache_dir=settings.model_cache_dir,
        ).to(self.device).eval()
        logger.info("SigLIP 2 loaded")

    def _load_insightface(self) -> None:
        from insightface.app import FaceAnalysis
        from src.config import get_settings
        import os
        settings = get_settings()

        logger.info("Loading InsightFace buffalo_l...")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
            if self.device == "cuda" else ["CPUExecutionProvider"]

        self._face_app = FaceAnalysis(
            name="buffalo_l",
            root=settings.model_cache_dir,
            providers=providers,
        )
        self._face_app.prepare(ctx_id=0 if self.device == "cuda" else -1, det_size=(640, 640))
        logger.info("InsightFace loaded")

    @property
    def is_loaded(self) -> bool:
        return self._loaded
