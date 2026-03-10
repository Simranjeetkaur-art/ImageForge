from sqlalchemy import Column, Integer, Float, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy import String
from sqlalchemy.sql import func
from src.infrastructure.database import Base


class SearchHistory(Base):
    __tablename__ = "search_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    query_image_id = Column(Integer, ForeignKey("images.id"), nullable=True)
    models_used = Column(ARRAY(String(128)), nullable=True)
    top_k = Column(Integer, nullable=True)
    threshold = Column(Float, nullable=True)
    result_count = Column(Integer, nullable=True)
    processing_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, server_default=func.now(), index=True)
