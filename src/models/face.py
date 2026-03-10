from sqlalchemy import Column, Integer, String, LargeBinary, Float, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from src.infrastructure.database import Base


class Face(Base):
    __tablename__ = "faces"

    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(Integer, ForeignKey("images.id", ondelete="CASCADE"), nullable=False, index=True)
    face_index = Column(Integer, nullable=False)
    bbox = Column(JSONB, nullable=False)
    landmarks = Column(JSONB, nullable=True)
    embedding = Column(LargeBinary, nullable=False)  # 512-D ArcFace, float32
    det_score = Column(Float, nullable=True)
    age = Column(Integer, nullable=True)
    gender = Column(String(1), nullable=True)
    faiss_idx = Column(Integer, nullable=True)
    created_at = Column(DateTime, server_default=func.now())

    image = relationship("Image", back_populates="faces")
