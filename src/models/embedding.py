from sqlalchemy import Column, Integer, String, LargeBinary, DateTime, ForeignKey, UniqueConstraint
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from src.infrastructure.database import Base


class Embedding(Base):
    __tablename__ = "embeddings"

    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(Integer, ForeignKey("images.id", ondelete="CASCADE"), nullable=False, index=True)
    model_type = Column(String(32), nullable=False)  # clip, dinov2, siglip2
    vector = Column(LargeBinary, nullable=False)  # numpy float32 serialized
    dimension = Column(Integer, nullable=False)
    faiss_idx = Column(Integer, nullable=True)
    created_at = Column(DateTime, server_default=func.now())

    image = relationship("Image", back_populates="embeddings")

    __table_args__ = (UniqueConstraint("image_id", "model_type"),)
