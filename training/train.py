"""Training script for sentiment classification model."""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

import yaml

try:
    import torch
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from tqdm import tqdm
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install torch transformers tqdm")
    sys.exit(1)

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.dataset import SentimentDataset
from training.model import SentimentClassifier


class Trainer:
    """Trainer for sentiment classification model."""

    def __init__(self, config_path: str = "training/config.yaml"):
        """Load configuration and initialize trainer."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Select best available device: CUDA > MPS > CPU
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')
        print(f"🖥️  Using device: {self.device}")

        # Create output directories
        self.checkpoint_dir = Path(self.config['output']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train(self, model_name: str = None) -> SentimentClassifier:
        """
        Train a single model.

        Args:
            model_name: Pretrained model name (uses first from config if None)

        Returns:
            Trained model
        """
        if model_name is None:
            model_name = self.config['model']['base_models'][0]

        print(f"\n🚀 Training: {model_name}")
        print("=" * 60)

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Load datasets
        data_dir = Path(self.config['output']['data_dir'])
        train_dataset = SentimentDataset.from_csv(
            str(data_dir / 'train.csv'),
            tokenizer,
            max_length=self.config['model']['max_length']
        )
        val_dataset = SentimentDataset.from_csv(
            str(data_dir / 'val.csv'),
            tokenizer,
            max_length=self.config['model']['max_length']
        )

        # Create dataloaders
        batch_size = self.config['training']['batch_size']
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size
        )

        # Initialize model
        model = SentimentClassifier(
            model_name=model_name,
            num_labels=self.config['model']['num_labels'],
            hidden_dropout_prob=self.config['model']['hidden_dropout_prob']
        )
        model.to(self.device)

        # Optimizer
        optimizer = AdamW(
            model.parameters(),
            lr=float(self.config['training']['learning_rate']),
            weight_decay=float(self.config['training']['weight_decay'])
        )

        # Scheduler
        total_steps = len(train_loader) * self.config['training']['epochs']
        warmup_steps = int(total_steps * self.config['training']['warmup_ratio'])
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # Training loop
        best_val_acc = 0
        best_model_path = None

        for epoch in range(self.config['training']['epochs']):
            print(f"\n📍 Epoch {epoch + 1}/{self.config['training']['epochs']}")

            # Train
            train_loss = self._train_epoch(model, train_loader, optimizer, scheduler)
            print(f"   Train Loss: {train_loss:.4f}")

            # Validate
            val_loss, val_acc = self._validate(model, val_loader)
            print(f"   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model_short_name = model_name.split('/')[-1]
                best_model_path = self.checkpoint_dir / f"{model_short_name}_best"
                model.save_pretrained(str(best_model_path))
                print(f"   ✓ Saved best model (acc: {val_acc:.4f})")

        print(f"\n✅ Training complete! Best accuracy: {best_val_acc:.4f}")
        return model

    def _train_epoch(self, model, train_loader, optimizer, scheduler) -> float:
        """Train one epoch."""
        model.train()
        total_loss = 0

        progress = tqdm(train_loader, desc="Training", leave=False)
        for batch in progress:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            optimizer.zero_grad()

            loss, _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                self.config['training']['max_grad_norm']
            )

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            progress.set_postfix({'loss': loss.item()})

        return total_loss / len(train_loader)

    @torch.no_grad()
    def _validate(self, model, val_loader) -> tuple:
        """Validate model."""
        model.eval()
        total_loss = 0
        correct = 0
        total = 0

        for batch in val_loader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            loss, logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return total_loss / len(val_loader), correct / total

    def train_ensemble(self) -> list:
        """Train all models in the ensemble."""
        models = []
        for model_name in self.config['model']['base_models']:
            model = self.train(model_name)
            models.append(model)
        return models


def main():
    parser = argparse.ArgumentParser(description="Train sentiment model")
    parser.add_argument(
        "--config", "-c",
        default="training/config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--model", "-m",
        help="Specific model to train (trains first in config if not specified)"
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Train all models in ensemble"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("  Sentiment Model Training")
    print("=" * 60)

    trainer = Trainer(args.config)

    if args.ensemble:
        trainer.train_ensemble()
    else:
        trainer.train(args.model)


if __name__ == "__main__":
    main()
