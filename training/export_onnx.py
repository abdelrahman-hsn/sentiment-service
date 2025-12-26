"""Export trained model to ONNX format."""

import os
import sys
import argparse
from pathlib import Path

try:
    import torch
    import onnx
    from transformers import AutoTokenizer
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install torch onnx transformers")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.model import SentimentClassifier


class ONNXExporter:
    """Export PyTorch model to ONNX format for production inference."""

    def __init__(self,
                 model: SentimentClassifier,
                 tokenizer_name: str = "aubmindlab/bert-base-arabertv02"):
        """
        Initialize exporter.

        Args:
            model: Trained PyTorch model
            tokenizer_name: Tokenizer to use for input specs
        """
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def export(self,
               output_path: str,
               max_length: int = 128,
               opset_version: int = 14) -> str:
        """
        Export model to ONNX.

        Args:
            output_path: Path to save ONNX model
            max_length: Maximum sequence length
            opset_version: ONNX opset version

        Returns:
            Path to saved model
        """
        print(f"📦 Exporting to ONNX: {output_path}")

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

        # Set model to eval mode
        self.model.eval()

        # Create dummy input
        dummy_text = "هذا نص تجريبي للتصدير"
        inputs = self.tokenizer(
            dummy_text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Export
        torch.onnx.export(
            self.model,
            (inputs['input_ids'], inputs['attention_mask']),
            output_path,
            input_names=['input_ids', 'attention_mask'],
            output_names=['logits'],
            dynamic_axes={
                'input_ids': {0: 'batch_size'},
                'attention_mask': {0: 'batch_size'},
                'logits': {0: 'batch_size'}
            },
            opset_version=opset_version,
            do_constant_folding=True
        )

        # Verify
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)

        print(f"✓ Exported successfully!")
        print(f"   Size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")

        return output_path

    @classmethod
    def from_checkpoint(cls,
                        checkpoint_path: str,
                        tokenizer_name: str = None) -> 'ONNXExporter':
        """
        Create exporter from saved checkpoint.

        Args:
            checkpoint_path: Path to model checkpoint directory
            tokenizer_name: Optional tokenizer name override
        """
        model = SentimentClassifier.from_pretrained(checkpoint_path)

        if tokenizer_name is None:
            tokenizer_name = model.model_name

        return cls(model, tokenizer_name)


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument(
        "--checkpoint", "-c",
        required=True,
        help="Path to model checkpoint directory"
    )
    parser.add_argument(
        "--output", "-o",
        default="models/sentiment_ensemble.onnx",
        help="Output ONNX file path"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence length"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("  ONNX Model Export")
    print("=" * 60)

    exporter = ONNXExporter.from_checkpoint(args.checkpoint)
    exporter.export(args.output, max_length=args.max_length)


if __name__ == "__main__":
    main()
