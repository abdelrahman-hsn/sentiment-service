"""Data preprocessing for training."""
from __future__ import annotations

import os
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import pandas as pd
    _pandas_import_error = None
except ImportError as e:
    pd = None
    _pandas_import_error = str(e)

from app.preprocessor import ArabicPreprocessor


class TrainingPreprocessor:
    """Preprocess datasets for model training."""

    # Label normalization mapping
    LABEL_MAP = {
        # Positive variants
        'positive': 'positive',
        'pos': 'positive',
        '1': 'positive',
        '2': 'positive',  # Some datasets use 2 for positive
        'إيجابي': 'positive',

        # Negative variants
        'negative': 'negative',
        'neg': 'negative',
        '-1': 'negative',
        '0': 'negative',  # Some datasets use 0 for negative
        'سلبي': 'negative',

        # Neutral variants
        'neutral': 'neutral',
        'neu': 'neutral',
        'objective': 'neutral',
        'محايد': 'neutral',
    }

    def __init__(self,
                 raw_dir: str = "data/raw",
                 output_dir: str = "data/processed",
                 min_length: int = 3,
                 max_length: int = 512):
        """
        Initialize preprocessor.

        Args:
            raw_dir: Directory containing raw datasets
            output_dir: Directory for processed output
            min_length: Minimum text length (characters)
            max_length: Maximum text length (characters)
        """
        self.raw_dir = Path(raw_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.min_length = min_length
        self.max_length = max_length

        self.text_preprocessor = ArabicPreprocessor(
            remove_emojis=False,  # Keep emojis for sentiment
            remove_urls=True,
            remove_mentions=True
        )

    def process_all(self) -> pd.DataFrame:
        """
        Process all datasets in raw directory.

        Returns:
            Combined DataFrame with processed data
        """
        if pd is None:
            raise ImportError(f"pandas import failed: {_pandas_import_error or 'not installed'}")

        all_data = []

        # Process each file in raw directory
        for file_path in self.raw_dir.glob("*.csv"):
            print(f"📄 Processing {file_path.name}...")
            try:
                df = self._process_file(file_path)
                all_data.append(df)
                print(f"   ✓ {len(df)} samples processed")
            except Exception as e:
                print(f"   ✗ Error: {e}")

        if not all_data:
            print("⚠️  No data processed. Creating sample data...")
            return self._create_sample_data()

        # Combine all datasets
        combined = pd.concat(all_data, ignore_index=True)

        # Remove duplicates
        original_len = len(combined)
        combined = combined.drop_duplicates(subset=['text'])
        print(f"\n🔄 Removed {original_len - len(combined)} duplicates")

        # Balance classes
        combined = self._balance_classes(combined)

        # Save processed data
        output_path = self.output_dir / "combined.csv"
        combined.to_csv(output_path, index=False, encoding='utf-8')
        print(f"\n💾 Saved to {output_path}")

        return combined

    def _process_file(self, file_path: Path) -> pd.DataFrame:
        """Process a single CSV file."""
        df = pd.read_csv(file_path, encoding='utf-8')

        # Identify text and label columns
        text_col = self._find_column(df, ['text', 'content', 'review', 'tweet', 'sentence'])
        label_col = self._find_column(df, ['label', 'sentiment', 'class', 'polarity'])

        if text_col is None or label_col is None:
            raise ValueError(f"Could not identify text/label columns in {file_path.name}")

        # Create standardized DataFrame
        processed = pd.DataFrame({
            'text': df[text_col].astype(str),
            'label': df[label_col].astype(str).str.lower()
        })

        # Normalize labels
        processed['label'] = processed['label'].map(
            lambda x: self.LABEL_MAP.get(x.strip(), None)
        )

        # Drop rows with invalid labels
        processed = processed.dropna(subset=['label'])

        # Clean text
        processed['text'] = processed['text'].apply(self.text_preprocessor.clean)

        # Filter by length
        processed = processed[
            (processed['text'].str.len() >= self.min_length) &
            (processed['text'].str.len() <= self.max_length)
        ]

        # Detect dialect (optional column)
        processed['dialect'] = processed['text'].apply(
            self.text_preprocessor.detect_dialect
        )

        # Add source
        processed['source'] = file_path.stem

        return processed

    def _find_column(self, df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        """Find matching column name from candidates."""
        df_cols_lower = {c.lower(): c for c in df.columns}
        for candidate in candidates:
            if candidate.lower() in df_cols_lower:
                return df_cols_lower[candidate.lower()]
        return None

    def _balance_classes(self, df: pd.DataFrame,
                        max_ratio: float = 2.0) -> pd.DataFrame:
        """
        Balance class distribution.

        Args:
            df: Input DataFrame
            max_ratio: Maximum ratio between largest and smallest class

        Returns:
            Balanced DataFrame
        """
        class_counts = df['label'].value_counts()
        print(f"\n📊 Class distribution before balancing:")
        for label, count in class_counts.items():
            print(f"   {label}: {count}")

        min_count = class_counts.min()
        max_allowed = int(min_count * max_ratio)

        balanced_dfs = []
        for label in class_counts.index:
            label_df = df[df['label'] == label]
            if len(label_df) > max_allowed:
                label_df = label_df.sample(n=max_allowed, random_state=42)
            balanced_dfs.append(label_df)

        balanced = pd.concat(balanced_dfs, ignore_index=True)
        balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"\n📊 Class distribution after balancing:")
        for label, count in balanced['label'].value_counts().items():
            print(f"   {label}: {count}")

        return balanced

    def _create_sample_data(self) -> pd.DataFrame:
        """Create sample data when no files available."""
        sample_data = [
            {"text": "شكراً جداً خدمة ممتازة", "label": "positive", "dialect": "msa"},
            {"text": "ده مش كويس خالص", "label": "negative", "dialect": "egyptian"},
            {"text": "عايز أعرف السعر", "label": "neutral", "dialect": "egyptian"},
            {"text": "يعطيكم العافية", "label": "positive", "dialect": "gulf"},
            {"text": "مو زين ابداً", "label": "negative", "dialect": "gulf"},
            {"text": "كتير منيح يسلمو", "label": "positive", "dialect": "levantine"},
        ]

        df = pd.DataFrame(sample_data)
        df['source'] = 'sample'

        output_path = self.output_dir / "combined.csv"
        df.to_csv(output_path, index=False, encoding='utf-8')

        return df

    def split_data(self,
                   train_ratio: float = 0.8,
                   val_ratio: float = 0.1,
                   test_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train/val/test sets.

        Args:
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio

        Returns:
            Tuple of (train, val, test) DataFrames
        """
        if pd is None:
            raise ImportError(f"pandas import failed: {_pandas_import_error or 'not installed'}")

        # Load combined data
        combined_path = self.output_dir / "combined.csv"
        if not combined_path.exists():
            raise FileNotFoundError(f"No processed data found at {combined_path}")

        df = pd.read_csv(combined_path, encoding='utf-8')
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        # Calculate split indices
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        train = df[:train_end]
        val = df[train_end:val_end]
        test = df[val_end:]

        # Save splits
        train.to_csv(self.output_dir / "train.csv", index=False, encoding='utf-8')
        val.to_csv(self.output_dir / "val.csv", index=False, encoding='utf-8')
        test.to_csv(self.output_dir / "test.csv", index=False, encoding='utf-8')

        print(f"\n📁 Data splits:")
        print(f"   Train: {len(train)} samples")
        print(f"   Val:   {len(val)} samples")
        print(f"   Test:  {len(test)} samples")

        return train, val, test


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Preprocess training data")
    parser.add_argument("--raw", default="data/raw", help="Raw data directory")
    parser.add_argument("--output", "-o", default="data/processed", help="Output directory")
    parser.add_argument("--split", action="store_true", help="Also split into train/val/test")
    parser.add_argument("--limit", "-n", type=int, default=None, help="Limit total samples (for faster training)")

    args = parser.parse_args()

    print("=" * 60)
    print("  Training Data Preprocessor")
    print("=" * 60)

    preprocessor = TrainingPreprocessor(
        raw_dir=args.raw,
        output_dir=args.output
    )

    df = preprocessor.process_all()

    # Apply limit if specified
    if args.limit and len(df) > args.limit:
        print(f"\n⚡ Limiting to {args.limit:,} samples for faster training...")
        df = df.sample(n=args.limit, random_state=42)
        # Save limited combined data
        combined_path = preprocessor.output_dir / "combined.csv"
        df.to_csv(combined_path, index=False, encoding='utf-8')

    print(f"\n✓ Total samples: {len(df):,}")

    if args.split:
        preprocessor.split_data()


if __name__ == "__main__":
    main()
