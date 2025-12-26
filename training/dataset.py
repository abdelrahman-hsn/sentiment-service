"""PyTorch Dataset class for sentiment data."""

import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional

try:
    import pandas as pd
except ImportError:
    pd = None


class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment classification."""

    LABEL_TO_ID = {
        'negative': 0,
        'neutral': 1,
        'positive': 2
    }

    ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

    def __init__(self,
                 texts: List[str],
                 labels: List[str],
                 tokenizer,
                 max_length: int = 128):
        """
        Initialize dataset.

        Args:
            texts: List of input texts
            labels: List of sentiment labels
            tokenizer: Huggingface tokenizer
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = [self.LABEL_TO_ID[l] for l in labels]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }

    @classmethod
    def from_csv(cls,
                 path: str,
                 tokenizer,
                 text_col: str = 'text',
                 label_col: str = 'label',
                 max_length: int = 128) -> 'SentimentDataset':
        """
        Create dataset from CSV file.

        Args:
            path: Path to CSV file
            tokenizer: Huggingface tokenizer
            text_col: Name of text column
            label_col: Name of label column
            max_length: Maximum sequence length

        Returns:
            SentimentDataset instance
        """
        if pd is None:
            raise ImportError("pandas not installed")

        df = pd.read_csv(path, encoding='utf-8')
        texts = df[text_col].tolist()
        labels = df[label_col].tolist()

        return cls(texts, labels, tokenizer, max_length)
