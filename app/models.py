from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, DateTime, Float, Text
from datetime import datetime
import uuid

class Base(DeclarativeBase):
    pass

class InferenceLog(Base):
    __tablename__ = "inference_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)

    input_text: Mapped[str] = mapped_column(Text)
    latency_ms: Mapped[float] = mapped_column(Float)

    # store JSON as text for SQLite simplicity
    predictions_json: Mapped[str] = mapped_column(Text)
