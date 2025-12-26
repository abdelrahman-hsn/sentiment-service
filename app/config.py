"""Configuration settings for the Sentiment Analysis Service."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    """Application settings loaded from environment variables."""

    # RabbitMQ
    rabbitmq_url: str = os.getenv("RABBITMQ_URL", "amqp://guest:guest@localhost:5672")

    # Model
    model_path: str = os.getenv("MODEL_PATH", "models/sentiment_ensemble.onnx")
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.7"))

    # Worker
    workers: int = int(os.getenv("WORKERS", "5"))
    prefetch_count: int = int(os.getenv("PREFETCH_COUNT", "10"))

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # Queues
    input_queue: str = "sentiment.analyze"
    output_queue: str = "sentiment.result"


settings = Settings()
