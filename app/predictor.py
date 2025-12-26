"""ONNX-based sentiment predictor for Arabic text."""

import os
import numpy as np
from typing import Dict, List, Optional

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None

from app.preprocessor import ArabicPreprocessor


class EnsemblePredictor:
    """
    Ensemble sentiment predictor using ONNX model for inference.

    Provides sentiment classification (positive, neutral, negative) with
    confidence scores, emotion detection, and dialect identification.
    """

    LABELS = ['negative', 'neutral', 'positive']

    # Emotion mappings based on sentiment
    EMOTIONS = {
        'negative': ['angry', 'frustrated', 'disappointed', 'annoyed', 'upset'],
        'positive': ['happy', 'satisfied', 'grateful', 'pleased', 'delighted'],
        'neutral': ['inquiring', 'requesting']
    }

    # High-intensity emotion phrases (Arabic/English)
    INTENSITY_MARKERS = {
        'high_negative': [
            'جداً', 'خالص', 'أبداً', 'never', 'worst', 'terrible',
            '!!!', 'غاضب', 'زهقت', 'مستحيل', 'unacceptable'
        ],
        'high_positive': [
            'ممتاز', 'رائع', 'excellent', 'amazing', 'best', 'love',
            'شكراً جزيلاً', 'تسلمو', 'يعطيكم العافية'
        ]
    }

    def __init__(self, model_path: Optional[str] = None, use_mock: bool = False):
        """
        Initialize the predictor.

        Args:
            model_path: Path to ONNX model file. If None, uses mock prediction.
            use_mock: Force mock mode even if model exists (for testing)
        """
        self.preprocessor = ArabicPreprocessor()
        self.session = None
        self.tokenizer = None
        self.use_mock = use_mock

        if not use_mock and model_path and os.path.exists(model_path):
            self._load_model(model_path)
        else:
            self.use_mock = True
            print("⚠️  Running in mock mode (no model loaded)")

    def _load_model(self, model_path: str) -> None:
        """Load ONNX model and tokenizer."""
        if ort is None:
            raise ImportError("onnxruntime not installed. Run: pip install onnxruntime")
        if AutoTokenizer is None:
            raise ImportError("transformers not installed. Run: pip install transformers")

        print(f"Loading model from {model_path}...")

        # Load ONNX model
        self.session = ort.InferenceSession(
            model_path,
            providers=['CPUExecutionProvider']
        )

        # Load tokenizer (AraBERT for Arabic text)
        self.tokenizer = AutoTokenizer.from_pretrained(
            "aubmindlab/bert-base-arabertv02"
        )

        print("✓ Model loaded successfully")

    def predict(self, text: str) -> Dict:
        """
        Predict sentiment for given text.

        Args:
            text: Raw input text (Arabic or English)

        Returns:
            Dictionary with:
                - label: 'positive', 'neutral', or 'negative'
                - score: Confidence score (0-1)
                - emotions: List of detected emotions
                - dialect: Detected Arabic dialect
                - intensity: 'high', 'medium', or 'low'
        """
        # Preprocess text
        clean_text = self.preprocessor.clean(text)

        if not clean_text:
            return self._empty_result()

        # Get prediction
        if self.use_mock:
            probs = self._mock_predict(text, clean_text)
        else:
            probs = self._model_predict(clean_text)

        # Get label and score
        label_idx = int(np.argmax(probs))
        label = self.LABELS[label_idx]
        score = float(probs[label_idx])

        # Detect dialect
        dialect = self.preprocessor.detect_dialect(text)

        # Determine emotions and intensity
        intensity = self._detect_intensity(text, label)
        emotions = self._get_emotions(label, intensity)

        return {
            'label': label,
            'score': score,
            'emotions': emotions,
            'dialect': dialect,
            'intensity': intensity
        }

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Predict sentiment for multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of prediction dictionaries
        """
        return [self.predict(text) for text in texts]

    def _model_predict(self, text: str) -> np.ndarray:
        """Run actual ONNX model inference."""
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="np",
            max_length=128,
            padding="max_length",
            truncation=True
        )

        # Run inference
        outputs = self.session.run(
            None,
            {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            }
        )

        # Apply softmax
        return self._softmax(outputs[0][0])

    def _mock_predict(self, raw_text: str, clean_text: str) -> np.ndarray:
        """
        Mock prediction based on keyword analysis.

        Used when model is not available (testing/development).
        """
        # Keyword-based sentiment (for demo/testing)
        negative_words = [
            'سيء', 'سيئة', 'مش كويس', 'مو زين', 'غاضب', 'زهقت',
            'مستحيل', 'never', 'terrible', 'worst', 'bad', 'angry',
            'مش منيح', 'ما بتردوا', 'horrible', 'unacceptable'
        ]

        positive_words = [
            'شكراً', 'ممتاز', 'رائع', 'تمام', 'زين', 'مزيان',
            'منيح', 'يسلمو', 'thanks', 'great', 'excellent', 'love',
            'happy', 'satisfied', 'يعطيكم العافية', 'تسلمون'
        ]

        text_lower = (raw_text + ' ' + clean_text).lower()

        neg_count = sum(1 for w in negative_words if w in text_lower)
        pos_count = sum(1 for w in positive_words if w in text_lower)

        if neg_count > pos_count:
            return np.array([0.85, 0.10, 0.05])  # negative
        elif pos_count > neg_count:
            return np.array([0.05, 0.10, 0.85])  # positive
        else:
            return np.array([0.15, 0.70, 0.15])  # neutral

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Apply softmax to logits."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()

    def _detect_intensity(self, text: str, label: str) -> str:
        """Detect emotional intensity from text."""
        text_lower = text.lower()

        if label == 'negative':
            markers = self.INTENSITY_MARKERS['high_negative']
        elif label == 'positive':
            markers = self.INTENSITY_MARKERS['high_positive']
        else:
            return 'low'

        match_count = sum(1 for m in markers if m.lower() in text_lower)

        if match_count >= 2:
            return 'high'
        elif match_count == 1:
            return 'medium'
        return 'low'

    def _get_emotions(self, label: str, intensity: str) -> List[str]:
        """Get relevant emotions based on sentiment and intensity."""
        emotions = self.EMOTIONS.get(label, [])

        if intensity == 'high' and label == 'negative':
            return ['angry', 'frustrated']
        elif intensity == 'high' and label == 'positive':
            return ['delighted', 'grateful']
        elif emotions:
            return emotions[:2]

        return []

    def _empty_result(self) -> Dict:
        """Return empty result for invalid input."""
        return {
            'label': 'neutral',
            'score': 0.0,
            'emotions': [],
            'dialect': 'unknown',
            'intensity': 'low'
        }
