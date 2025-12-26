"""Sentiment classification model architecture."""

import torch
import torch.nn as nn
from typing import Optional, Tuple

try:
    from transformers import AutoModel, AutoConfig
except ImportError:
    AutoModel = None
    AutoConfig = None


class SentimentClassifier(nn.Module):
    """
    Sentiment classifier using pre-trained transformer backbone.

    Supports any HuggingFace transformer model (AraBERT, CAMeL-BERT, MARBERT, etc.)
    """

    def __init__(self,
                 model_name: str = "aubmindlab/bert-base-arabertv02",
                 num_labels: int = 3,
                 hidden_dropout_prob: float = 0.1,
                 freeze_base: bool = False):
        """
        Initialize classifier.

        Args:
            model_name: Pretrained model identifier
            num_labels: Number of output classes
            hidden_dropout_prob: Dropout probability
            freeze_base: Whether to freeze base model weights
        """
        super().__init__()

        if AutoModel is None:
            raise ImportError("transformers not installed")

        # Load pretrained model
        self.config = AutoConfig.from_pretrained(model_name)
        self.base_model = AutoModel.from_pretrained(model_name)

        # Freeze base if requested
        if freeze_base:
            for param in self.base_model.parameters():
                param.requires_grad = False

        # Classification head
        hidden_size = self.config.hidden_size
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)

        self.num_labels = num_labels
        self.model_name = model_name

    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass.

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            labels: Optional labels for loss computation

        Returns:
            Tuple of (loss, logits) or just logits if no labels
        """
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Use [CLS] token representation
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)

        if loss is not None:
            return loss, logits
        return (logits,)

    def save_pretrained(self, path: str) -> None:
        """Save model to directory."""
        import os
        os.makedirs(path, exist_ok=True)

        # Save full model state
        torch.save({
            'model_state_dict': self.state_dict(),
            'model_name': self.model_name,
            'num_labels': self.num_labels,
            'config': self.config
        }, os.path.join(path, 'pytorch_model.bin'))

    @classmethod
    def from_pretrained(cls, path: str) -> 'SentimentClassifier':
        """Load model from directory."""
        import os
        checkpoint = torch.load(
            os.path.join(path, 'pytorch_model.bin'),
            map_location='cpu',
            weights_only=False  # Required for PyTorch 2.6+ with non-tensor objects
        )

        model = cls(
            model_name=checkpoint['model_name'],
            num_labels=checkpoint['num_labels']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        return model


class EnsembleModel(nn.Module):
    """
    Ensemble of multiple sentiment classifiers.

    Combines predictions from multiple models using weighted averaging.
    """

    def __init__(self,
                 models: list,
                 weights: Optional[list] = None):
        """
        Initialize ensemble.

        Args:
            models: List of SentimentClassifier instances
            weights: Optional weights for each model
        """
        super().__init__()
        self.models = nn.ModuleList(models)

        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        self.weights = weights

    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Ensemble forward pass with weighted voting.

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask

        Returns:
            Averaged logits
        """
        all_logits = []

        for model, weight in zip(self.models, self.weights):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            all_logits.append(logits * weight)

        # Weighted average of logits
        return torch.stack(all_logits).sum(dim=0)
