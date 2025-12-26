"""Download and prepare Arabic sentiment datasets from HuggingFace and other sources."""
from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

import subprocess
import zipfile
import glob

# Check if kaggle Python API is available
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False
    KaggleApi = None


# HuggingFace datasets with Arabic sentiment data (VERIFIED FROM HUGGINGFACE SEARCH)
HF_DATASETS = {
    "ajgt_twitter_ar": {
        "name": "Arabic Jordanian General Tweets",
        "hf_path": "ajgt_twitter_ar",
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: "negative", 1: "positive"},
        "dialect": "levantine",
        "size": "~1,800 samples"
    },
    "labr": {
        "name": "LABR - Large Arabic Book Reviews",
        "hf_path": "labr",
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: "negative", 1: "negative", 2: "neutral", 3: "positive", 4: "positive"},
        "dialect": "msa",
        "size": "~63,000 samples"
    },
    "arabic_100k_reviews": {
        "name": "Arabic 100K Reviews (Books, Hotels, etc.)",
        "hf_path": "arbml/arabic_100k_reviews",
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: "negative", 1: "positive", 2: "neutral",
                      "Positive": "positive", "Negative": "negative", "Mixed": "neutral"},
        "dialect": "msa",
        "size": "~100,000 samples"
    },
    "madu_arabic_sentiment": {
        "name": "Madu Arabic Sentiment Dataset",
        "hf_path": "Madu786/Arabic_Sentiment_Dataset",
        "text_col": "text",
        "label_col": "class",
        "label_map": {"positive": "positive", "negative": "negative", "neutral": "neutral",
                      "Positive": "positive", "Negative": "negative", "Neutral": "neutral"},
        "dialect": "mixed",
        "size": "~100,000 samples"
    },
    "arsas_tweets": {
        "name": "ArSAS Arabic Speech-Act and Sentiment Tweets",
        "hf_path": "Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets",
        "text_col": "Tweet_text",
        "label_col": "Sentiment_label",
        "label_map": {"Positive": "positive", "Negative": "negative", "Neutral": "neutral",
                      "positive": "positive", "negative": "negative", "neutral": "neutral"},
        "dialect": "mixed",
        "size": "~18,700 samples"
    },
    "astd_tweets": {
        "name": "ASTD Arabic Sentiment Tweets Dataset",
        "hf_path": "Qanadil/ASTD_Arabic_Sentiment_Tweets_Dataset",
        "text_col": "text",
        "label_col": "label",
        "label_map": {"POS": "positive", "NEG": "negative", "NEUTRAL": "neutral",
                      "OBJ": "neutral", "SUBJ": "neutral"},
        "dialect": "egyptian",
        "size": "~3,300 samples"
    },
    "semeval_absa_arabic": {
        "name": "SemEval-2016 ABSA Arabic Reviews",
        "hf_path": "srinivasbilla/semeval-2016-absa-reviews-arabic",
        "text_col": "sentence",
        "label_col": "sentiment",
        "label_map": {"positive": "positive", "negative": "negative", "neutral": "neutral",
                      "conflict": "neutral"},
        "dialect": "msa",
        "size": "~13,100 samples"
    },
    "sepidm_arabic": {
        "name": "Sepidm Arabic Sentiment",
        "hf_path": "sepidmnorozy/Arabic_sentiment",
        "text_col": "text",
        "label_col": "label",
        "label_map": {"positive": "positive", "negative": "negative", "neutral": "neutral",
                      "Positive": "positive", "Negative": "negative", "Neutral": "neutral",
                      0: "negative", 1: "neutral", 2: "positive"},
        "dialect": "mixed",
        "size": "~3,500 samples"
    },
    "shein_reviews": {
        "name": "Arabic Reviews of SHEIN",
        "hf_path": "Ruqiya/Arabic_Reviews_of_SHEIN",
        "text_col": "text",
        "label_col": "label",
        "label_map": {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"},
        "dialect": "mixed",
        "size": "~2,400 samples"
    },
    "asas_twitter_corpus": {
        "name": "ASAS Arabic Sentiment Twitter Corpus",
        "hf_path": "asas-ai/Arabic_Sentiment_Twitter_Corpus",
        "text_col": "tweet",
        "label_col": "label",
        "label_map": {"pos": "positive", "neg": "negative",
                      "Positive": "positive", "Negative": "negative",
                      "positive": "positive", "negative": "negative"},
        "dialect": "mixed",
        "size": "~56,800 samples"
    },
}

# Kaggle datasets with Arabic sentiment data
# To download, install kaggle CLI: pip install kaggle
# Then run: kaggle datasets download -d <path>
KAGGLE_DATASETS = {
    "arabic_330k_reviews": {
        "name": "330K Arabic Sentiment Reviews",
        "kaggle_path": "abdallaellaithy/330k-arabic-sentiment-reviews",
        "size": "~330,000 samples",
        "dialect": "mixed"
    },
    "arabic_100k_reviews_kg": {
        "name": "Arabic 100K Reviews (Kaggle)",
        "kaggle_path": "abedkhooli/arabic-100k-reviews",
        "size": "~100,000 samples",
        "dialect": "msa"
    },
    "arabic_companies_reviews": {
        "name": "Arabic Companies Reviews",
        "kaggle_path": "mohamedalisalama/arabic-companies-reviews-for-sentiment-analysis",
        "size": "~67,000 samples",
        "dialect": "mixed"
    },
    "arabic_twitter_sentiment_kg": {
        "name": "Arabic Sentiment Twitter Corpus (Kaggle)",
        "kaggle_path": "mksaad/arabic-sentiment-twitter-corpus",
        "size": "~58,754 samples",
        "dialect": "mixed"
    },
    "egyptian_datasets": {
        "name": "Egyptian Book Reviews & Tweets",
        "kaggle_path": "mostafanofal/two-million-rows-egyptian-datasets",
        "size": "~63,000 samples",
        "dialect": "egyptian"
    },
    "hespress_comments": {
        "name": "Hespress Moroccan News Comments",
        "kaggle_path": "tariqmassaoudi/hespress",
        "size": "~10,000+ samples",
        "dialect": "moroccan"
    },
    "hotels_arabic_reviews": {
        "name": "Hotels Arabic Reviews",
        "kaggle_path": "mohamedramadan2040/hotels-arabic-reviews",
        "size": "~3,000 samples",
        "dialect": "msa"
    },
    "jumia_egypt_reviews": {
        "name": "Jumia Egypt E-commerce Reviews",
        "kaggle_path": "aliallam13/jumia-egypt-reviews",
        "size": "~1,000+ samples",
        "dialect": "egyptian"
    },
}

# Sample data for testing
SAMPLE_DATA = [
    # Egyptian
    {"text": "شكراً جداً، خدمة ممتازة!", "label": "positive", "dialect": "egyptian"},
    {"text": "تمام جداً، الموضوع اتحل", "label": "positive", "dialect": "egyptian"},
    {"text": "ممتاز! أنتوا رائعين", "label": "positive", "dialect": "egyptian"},
    {"text": "الخدمة دي جميلة جداً", "label": "positive", "dialect": "egyptian"},
    {"text": "ده مش كويس خالص!", "label": "negative", "dialect": "egyptian"},
    {"text": "أنا زهقت من الانتظار", "label": "negative", "dialect": "egyptian"},
    {"text": "خدمة سيئة جداً", "label": "negative", "dialect": "egyptian"},
    {"text": "أسوأ تجربة في حياتي", "label": "negative", "dialect": "egyptian"},
    {"text": "عايز أعرف حالة الطلب", "label": "neutral", "dialect": "egyptian"},
    {"text": "إيه مواعيد العمل؟", "label": "neutral", "dialect": "egyptian"},

    # Gulf
    {"text": "يعطيكم العافية، خدمة ممتازة", "label": "positive", "dialect": "gulf"},
    {"text": "مشكورين وايد", "label": "positive", "dialect": "gulf"},
    {"text": "حيل زين، تسلمون", "label": "positive", "dialect": "gulf"},
    {"text": "الله يعطيكم العافية", "label": "positive", "dialect": "gulf"},
    {"text": "هذا مو زين أبداً", "label": "negative", "dialect": "gulf"},
    {"text": "وين الخدمة؟ ما أحد رد علي", "label": "negative", "dialect": "gulf"},
    {"text": "أبي حل الحين", "label": "negative", "dialect": "gulf"},
    {"text": "زعلان من التأخير", "label": "negative", "dialect": "gulf"},
    {"text": "شلون أقدر أغير الطلب؟", "label": "neutral", "dialect": "gulf"},
    {"text": "وين فرعكم؟", "label": "neutral", "dialect": "gulf"},

    # Levantine
    {"text": "كتير منيح، يسلمو إيديكم", "label": "positive", "dialect": "levantine"},
    {"text": "شكراً كتير على المساعدة", "label": "positive", "dialect": "levantine"},
    {"text": "خدمة رائعة كتير", "label": "positive", "dialect": "levantine"},
    {"text": "هاد مش منيح أبداً", "label": "negative", "dialect": "levantine"},
    {"text": "شو هالخدمة؟ ما بتردوا", "label": "negative", "dialect": "levantine"},
    {"text": "مش راضي عن الخدمة", "label": "negative", "dialect": "levantine"},
    {"text": "كيف بقدر أتابع الطلب؟", "label": "neutral", "dialect": "levantine"},
    {"text": "شو ساعات الدوام؟", "label": "neutral", "dialect": "levantine"},

    # MSA
    {"text": "شكراً جزيلاً، خدمة ممتازة", "label": "positive", "dialect": "msa"},
    {"text": "أقدر جهودكم الرائعة", "label": "positive", "dialect": "msa"},
    {"text": "خدمة احترافية ومتميزة", "label": "positive", "dialect": "msa"},
    {"text": "سعيد جداً بالخدمة المقدمة", "label": "positive", "dialect": "msa"},
    {"text": "هذا غير مقبول على الإطلاق", "label": "negative", "dialect": "msa"},
    {"text": "أنا غاضب جداً من هذه المعاملة", "label": "negative", "dialect": "msa"},
    {"text": "خدمة سيئة للغاية", "label": "negative", "dialect": "msa"},
    {"text": "أريد الاستفسار عن الطلب", "label": "neutral", "dialect": "msa"},
    {"text": "ما هي ساعات العمل؟", "label": "neutral", "dialect": "msa"},
]


class DatasetDownloader:
    """Download and prepare Arabic sentiment datasets."""

    def __init__(self, output_dir: str = "data/raw"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def download_all(self, datasets: Optional[list] = None, limit: Optional[int] = None) -> Dict[str, Any]:
        """
        Download all or specified datasets.

        Args:
            datasets: List of dataset names (None = all)
            limit: Max samples per dataset (None = all)
        """
        if not HF_AVAILABLE:
            print("⚠️  Install datasets library: pip install datasets")
            print("   Falling back to sample data only...")
            self._create_sample_dataset()
            return {"sample": {"status": "success", "samples": len(SAMPLE_DATA)}}

        if datasets is None:
            datasets = list(HF_DATASETS.keys())

        results = {}
        total_samples = 0

        for name in datasets:
            if name == "sample":
                self._create_sample_dataset()
                results[name] = {"status": "success", "samples": len(SAMPLE_DATA)}
                total_samples += len(SAMPLE_DATA)
                continue

            if name not in HF_DATASETS:
                # Check if it's a Kaggle dataset
                if name in KAGGLE_DATASETS:
                    config = KAGGLE_DATASETS[name]
                    print(f"\n📥 {config['name']} ({config.get('size', 'unknown size')})")
                    print("-" * 50)
                    try:
                        count = self._download_kaggle_dataset(name, config)
                        results[name] = {"status": "success", "samples": count}
                        total_samples += count
                    except Exception as e:
                        print(f"   ✗ Error: {e}")
                        results[name] = {"status": "error", "message": str(e)}
                    continue
                else:
                    print(f"⚠️  Unknown dataset: {name}")
                    results[name] = {"status": "error", "message": "Unknown dataset"}
                    continue

            config = HF_DATASETS[name]
            print(f"\n📥 {config['name']} ({config.get('size', 'unknown size')})")
            print("-" * 50)

            try:
                count = self._download_hf_dataset(name, config, limit)
                results[name] = {"status": "success", "samples": count}
                total_samples += count
            except Exception as e:
                print(f"   ✗ Error: {e}")
                results[name] = {"status": "error", "message": str(e)}

        print(f"\n📊 Total samples downloaded: {total_samples:,}")
        return results

    def _download_hf_dataset(self, name: str, config: dict, limit: Optional[int] = None) -> int:
        """Download a HuggingFace dataset."""
        hf_path = config["hf_path"]
        hf_config = config.get("config")

        print(f"   Loading from HuggingFace: {hf_path}...")

        try:
            if hf_config:
                dataset = load_dataset(hf_path, hf_config, trust_remote_code=True)
            else:
                dataset = load_dataset(hf_path, trust_remote_code=True)
        except Exception as e:
            raise Exception(f"Failed to load {hf_path}: {e}")

        # Get the appropriate split
        split = config.get("split", "train")
        if split in dataset:
            data = dataset[split]
        elif "train" in dataset:
            data = dataset["train"]
        else:
            # Use first available split
            data = dataset[list(dataset.keys())[0]]

        # Apply limit if specified
        if limit and len(data) > limit:
            data = data.select(range(limit))

        # Extract text and labels
        text_col = config["text_col"]
        label_col = config.get("label_col")
        label_map = config.get("label_map", {})
        dialect = config.get("dialect", "mixed")

        rows = []
        for item in data:
            text = item.get(text_col, "")
            if not text or len(str(text).strip()) < 3:
                continue

            # Map label
            if label_col and label_col in item:
                raw_label = item[label_col]
                label = label_map.get(raw_label, str(raw_label).lower())
                if label not in ["positive", "negative", "neutral"]:
                    continue
            else:
                continue  # Skip if no valid label

            rows.append({
                "text": str(text).strip(),
                "label": label,
                "dialect": dialect,
                "source": name
            })

        if not rows:
            raise Exception("No valid samples found")

        # Save to CSV
        output_path = self.output_dir / f"{name}.csv"
        if pd is not None:
            df = pd.DataFrame(rows)
            df.to_csv(output_path, index=False, encoding='utf-8')
        else:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write("text,label,dialect,source\n")
                for row in rows:
                    text = row['text'].replace('"', '""')
                    f.write(f'"{text}",{row["label"]},{row["dialect"]},{row["source"]}\n')

        print(f"   ✓ Saved {len(rows):,} samples to {output_path}")
        return len(rows)

    def _create_sample_dataset(self) -> None:
        """Create built-in sample dataset."""
        output_path = self.output_dir / "sample.csv"

        if pd is not None:
            df = pd.DataFrame(SAMPLE_DATA)
            df["source"] = "sample"
            df.to_csv(output_path, index=False, encoding='utf-8')
        else:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write("text,label,dialect,source\n")
                for item in SAMPLE_DATA:
                    text = item['text'].replace('"', '""')
                    f.write(f'"{text}",{item["label"]},{item["dialect"]},sample\n')

        print(f"   ✓ Created sample dataset with {len(SAMPLE_DATA)} samples")

    def _download_kaggle_dataset(self, name: str, config: dict) -> int:
        """Download a Kaggle dataset using Kaggle Python API."""
        if not KAGGLE_AVAILABLE or KaggleApi is None:
            raise Exception("Kaggle API not available. Install: pip install kaggle")

        kaggle_path = config["kaggle_path"]
        print(f"   Downloading from Kaggle: {kaggle_path}...")

        # Create temp directory for download
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            # Initialize Kaggle API and download
            try:
                api = KaggleApi()
                api.authenticate()
                api.dataset_download_files(kaggle_path, path=tmpdir, unzip=True)
            except Exception as e:
                raise Exception(f"Kaggle download failed: {e}")

            # Find and extract zip file
            zip_files = glob.glob(os.path.join(tmpdir, '*.zip'))
            if zip_files:
                with zipfile.ZipFile(zip_files[0], 'r') as zf:
                    zf.extractall(tmpdir)

            # Find data files (CSV, Excel, JSON, TSV)
            data_files = []
            for ext in ['*.csv', '*.xlsx', '*.xls', '*.json', '*.tsv', '*.txt']:
                data_files.extend(glob.glob(os.path.join(tmpdir, '**/' + ext), recursive=True))

            if not data_files:
                raise Exception("No data files found in dataset")

            # Load and process data files
            if pd is None:
                raise Exception("pandas required for Kaggle datasets")

            total_rows = 0
            all_data = []

            for data_file in data_files:
                try:
                    # Load based on file type
                    ext = os.path.splitext(data_file)[1].lower()
                    if ext == '.csv':
                        df = pd.read_csv(data_file, encoding='utf-8', on_bad_lines='skip')
                    elif ext in ['.xlsx', '.xls']:
                        df = pd.read_excel(data_file)
                    elif ext == '.json':
                        df = pd.read_json(data_file)
                    elif ext == '.tsv' or ext == '.txt':
                        df = pd.read_csv(data_file, sep='\t', encoding='utf-8', on_bad_lines='skip')
                    else:
                        continue
                    # Try common column names
                    text_col = None
                    label_col = None

                    for col in ['text', 'review', 'comment', 'content', 'tweet', 'Text', 'Review']:
                        if col in df.columns:
                            text_col = col
                            break

                    for col in ['label', 'sentiment', 'rating', 'class', 'Label', 'Sentiment']:
                        if col in df.columns:
                            label_col = col
                            break

                    if text_col and label_col:
                        for _, row in df.iterrows():
                            text = str(row[text_col]).strip()
                            if len(text) < 3:
                                continue

                            raw_label = row[label_col]
                            # Map common label formats
                            label = None
                            if isinstance(raw_label, str):
                                raw_lower = raw_label.lower()
                                if 'pos' in raw_lower or raw_lower in ['1', 'positive']:
                                    label = 'positive'
                                elif 'neg' in raw_lower or raw_lower in ['0', 'negative']:
                                    label = 'negative'
                                elif 'neut' in raw_lower or raw_lower in ['2', 'neutral']:
                                    label = 'neutral'
                            elif isinstance(raw_label, (int, float)):
                                if raw_label >= 4:
                                    label = 'positive'
                                elif raw_label <= 2:
                                    label = 'negative'
                                else:
                                    label = 'neutral'

                            if label:
                                all_data.append({
                                    'text': text,
                                    'label': label,
                                    'dialect': config.get('dialect', 'mixed'),
                                    'source': name
                                })
                except Exception:
                    continue

            if not all_data:
                raise Exception("No valid samples extracted from Kaggle dataset")

            # Save to CSV
            output_df = pd.DataFrame(all_data)
            output_path = self.output_dir / f"{name}.csv"
            output_df.to_csv(output_path, index=False, encoding='utf-8')

            print(f"   ✓ Saved {len(all_data):,} samples to {output_path}")
            return len(all_data)

    def list_datasets(self) -> None:
        """Print available datasets."""
        print("\n📚 Available HuggingFace Datasets (auto-download):")
        print("=" * 70)
        print(f"{'Name':<20} {'Dialect':<12} {'Size':<18} {'Description'}")
        print("-" * 70)

        for name, config in HF_DATASETS.items():
            dialect = config.get("dialect", "mixed")
            size = config.get("size", "unknown")
            desc = config["name"][:30]
            print(f"{name:<20} {dialect:<12} {size:<18} {desc}")

        print("-" * 70)
        print(f"{'sample':<20} {'mixed':<12} {'~40 samples':<18} Built-in sample data")
        print("=" * 70)

        print("\n📦 Available Kaggle Datasets (manual download):")
        print("=" * 70)
        print(f"{'Name':<25} {'Dialect':<12} {'Size':<18}")
        print("-" * 70)

        for name, config in KAGGLE_DATASETS.items():
            dialect = config.get("dialect", "mixed")
            size = config.get("size", "unknown")
            print(f"{name:<25} {dialect:<12} {size:<18}")

        print("=" * 70)
        print("\n📥 To download Kaggle datasets:")
        print("   1. pip install kaggle")
        print("   2. Configure API: ~/.kaggle/kaggle.json")
        print("   3. kaggle datasets download -d <kaggle_path>")

        if not HF_AVAILABLE:
            print("\n⚠️  Install datasets library to download: pip install datasets")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Download Arabic sentiment datasets")
    parser.add_argument("--output", "-o", default="data/raw", help="Output directory")
    parser.add_argument("--datasets", "-d", nargs="+", help="Specific datasets to download")
    parser.add_argument("--limit", "-n", type=int, help="Max samples per dataset")
    parser.add_argument("--list", "-l", action="store_true", help="List available datasets")
    parser.add_argument("--all", "-a", action="store_true", help="Download all datasets")

    args = parser.parse_args()

    downloader = DatasetDownloader(args.output)

    if args.list:
        downloader.list_datasets()
        return

    print("=" * 60)
    print("  Arabic Sentiment Dataset Downloader")
    print("=" * 60)

    if args.all:
        datasets = list(HF_DATASETS.keys()) + ["sample"]
    else:
        datasets = args.datasets

    results = downloader.download_all(datasets, args.limit)

    print("\n" + "=" * 60)
    print("  Download Summary")
    print("=" * 60)

    success_count = 0
    for name, result in results.items():
        if result["status"] == "success":
            print(f"  ✓ {name}: {result.get('samples', 0):,} samples")
            success_count += 1
        else:
            print(f"  ✗ {name}: {result.get('message', 'Failed')}")

    print(f"\n  Downloaded {success_count}/{len(results)} datasets successfully")


if __name__ == "__main__":
    main()
