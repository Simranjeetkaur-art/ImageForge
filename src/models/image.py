from sqlalchemy import Column, Integer, String, BigInteger, DateTime, ForeignKey
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from src.infrastructure.database import Base


class Image(Base):
    __tablename__ = "images"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    filename = Column(String(512), nullable=False)
    storage_path = Column(String(1024), nullable=False)
    thumb_path = Column(String(1024), nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    file_size = Column(BigInteger, nullable=True)
    mime_type = Column(String(64), nullable=True)
    face_count = Column(Integer, default=0)
    status = Column(String(32), default="pending", index=True)
    created_at = Column(DateTime, server_default=func.now())
    indexed_at = Column(DateTime, nullable=True)

    embeddings = relationship("Embedding", back_populates="image", cascade="all, delete-orphan")
    faces = relationship("Face", back_populates="image", cascade="all, delete-orphan")
