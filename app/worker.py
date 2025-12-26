"""RabbitMQ worker for processing sentiment analysis requests."""

import json
import os
import time
import signal
import sys
from typing import Optional

import pika
from pika.exceptions import AMQPConnectionError, AMQPChannelError

from app.config import settings
from app.predictor import EnsemblePredictor
from app.preprocessor import ArabicPreprocessor


class SentimentWorker:
    """
    RabbitMQ consumer that processes messages for sentiment analysis.

    Consumes from sentiment.analyze queue, processes with the predictor,
    and publishes results to sentiment.result queue.
    """

    def __init__(self):
        """Initialize worker with predictor and connection settings."""
        self.predictor = EnsemblePredictor(
            model_path=settings.model_path,
            use_mock=not os.path.exists(settings.model_path)
        )
        self.preprocessor = ArabicPreprocessor()

        self.connection: Optional[pika.BlockingConnection] = None
        self.channel: Optional[pika.channel.Channel] = None
        self.should_stop = False

        # Register signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, signum, frame):
        """Handle shutdown signals gracefully."""
        print(f"\n⚠️  Received signal {signum}, shutting down...")
        self.should_stop = True
        if self.connection and self.connection.is_open:
            self.connection.close()

    def connect(self, max_retries: int = 5, retry_delay: int = 5) -> None:
        """
        Connect to RabbitMQ with retry logic.

        Args:
            max_retries: Maximum connection attempts
            retry_delay: Seconds between retry attempts
        """
        for attempt in range(max_retries):
            try:
                print(f"Connecting to RabbitMQ (attempt {attempt + 1}/{max_retries})...")

                self.connection = pika.BlockingConnection(
                    pika.URLParameters(settings.rabbitmq_url)
                )
                self.channel = self.connection.channel()

                # Declare queues (idempotent)
                self.channel.queue_declare(
                    queue=settings.input_queue,
                    durable=True
                )
                self.channel.queue_declare(
                    queue=settings.output_queue,
                    durable=True
                )

                # Set prefetch for fair dispatch
                self.channel.basic_qos(
                    prefetch_count=settings.prefetch_count
                )

                print("✓ Connected to RabbitMQ")
                return

            except AMQPConnectionError as e:
                print(f"✗ Connection failed: {e}")
                if attempt < max_retries - 1:
                    print(f"  Retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                else:
                    raise

    def process_message(self, ch, method, properties, body) -> None:
        """
        Process a single message from the queue.

        Args:
            ch: Channel
            method: Delivery method
            properties: Message properties
            body: Message body (JSON)
        """
        start_time = time.time()

        try:
            # Parse message
            data = json.loads(body)
            message_id = data.get('message_id', 'unknown')

            print(f"📥 Processing message {message_id}...")

            # Validate required fields
            if 'content' not in data:
                raise ValueError("Missing 'content' field in message")

            # Run prediction
            result = self.predictor.predict(data['content'])

            # Build response
            response = {
                'message_id': data.get('message_id'),
                'conversation_id': data.get('conversation_id'),
                'account_id': data.get('account_id'),
                'sentiment': {
                    'label': result['label'],
                    'score': result['score'],
                    'emotions': result['emotions'],
                    'dialect': result['dialect'],
                    'intensity': result['intensity'],
                    'needs_review': result['score'] < settings.confidence_threshold
                }
            }

            # Publish result
            self.channel.basic_publish(
                exchange='',
                routing_key=settings.output_queue,
                body=json.dumps(response),
                properties=pika.BasicProperties(
                    delivery_mode=2,  # Persistent
                    content_type='application/json'
                )
            )

            # Acknowledge message
            ch.basic_ack(delivery_tag=method.delivery_tag)

            elapsed = (time.time() - start_time) * 1000
            emoji = self._get_emoji(result['label'])
            print(
                f"  ✓ {emoji} {result['label']} "
                f"(score: {result['score']:.2f}, {elapsed:.1f}ms)"
            )

        except json.JSONDecodeError as e:
            print(f"  ✗ Invalid JSON: {e}")
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

        except ValueError as e:
            print(f"  ✗ Validation error: {e}")
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

        except Exception as e:
            print(f"  ✗ Processing error: {e}")
            # Requeue for retry on unexpected errors
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

    def _get_emoji(self, label: str) -> str:
        """Get emoji for sentiment label."""
        return {
            'positive': '😊',
            'neutral': '😐',
            'negative': '😠'
        }.get(label, '❓')

    def run(self) -> None:
        """Start consuming messages from the queue."""
        self.connect()

        print(f"\n🚀 Sentiment Worker started")
        print(f"   Input queue:  {settings.input_queue}")
        print(f"   Output queue: {settings.output_queue}")
        print(f"   Confidence threshold: {settings.confidence_threshold}")
        print(f"\nWaiting for messages... (Ctrl+C to exit)\n")

        self.channel.basic_consume(
            queue=settings.input_queue,
            on_message_callback=self.process_message
        )

        try:
            self.channel.start_consuming()
        except KeyboardInterrupt:
            print("\n👋 Worker stopped by user")
        except AMQPChannelError as e:
            print(f"Channel error: {e}")
            if not self.should_stop:
                self._reconnect_and_continue()
        finally:
            self._cleanup()

    def _reconnect_and_continue(self) -> None:
        """Attempt to reconnect and continue processing."""
        print("Attempting to reconnect...")
        try:
            self.connect()
            self.run()
        except Exception as e:
            print(f"Failed to reconnect: {e}")
            sys.exit(1)

    def _cleanup(self) -> None:
        """Clean up connections."""
        if self.connection and self.connection.is_open:
            try:
                self.connection.close()
                print("Connection closed")
            except Exception:
                pass


def main():
    """Entry point for the worker."""
    print("=" * 50)
    print("  Sentiment Analysis Worker")
    print("=" * 50)

    worker = SentimentWorker()
    worker.run()


if __name__ == '__main__':
    main()
