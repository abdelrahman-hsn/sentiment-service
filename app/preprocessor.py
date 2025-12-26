"""Arabic text preprocessing for sentiment analysis."""

import re
import unicodedata
from typing import Optional


class ArabicPreprocessor:
    """
    Preprocessor for Arabic text with dialect awareness.

    Handles normalization, cleaning, and standardization of Arabic text
    including various dialects (Egyptian, Gulf, Levantine, MSA, Maghrebi).
    """

    # Arabic diacritics (tashkeel)
    ARABIC_DIACRITICS = re.compile(r'[\u064B-\u0652\u0670]')

    # Arabic tatweel (stretching)
    TATWEEL = '\u0640'

    # Normalization mappings
    NORMALIZE_MAP = {
        'أ': 'ا', 'إ': 'ا', 'آ': 'ا',  # Alef variants
        'ة': 'ه',  # Ta marbuta
        'ى': 'ي',  # Alef maksura
        'ؤ': 'و',  # Waw hamza
        'ئ': 'ي',  # Ya hamza
    }

    # Common Arabic letter stretching in social media
    REPEATED_CHARS = re.compile(r'(.)\1{2,}')

    # URLs, mentions, hashtags
    URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
    MENTION_PATTERN = re.compile(r'@\w+')
    HASHTAG_PATTERN = re.compile(r'#(\w+)')

    # Emoji pattern
    EMOJI_PATTERN = re.compile("["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        u"\U0001F680-\U0001F6FF"  # transport & map symbols
        u"\U0001F1E0-\U0001F1FF"  # flags
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE)

    # Punctuation (keep Arabic and some English)
    PUNCT_PATTERN = re.compile(r'[^\w\s\u0600-\u06FF\u0750-\u077F!?.,،؟؛]')

    def __init__(self,
                 normalize_chars: bool = True,
                 remove_diacritics: bool = True,
                 remove_tatweel: bool = True,
                 remove_repeated: bool = True,
                 remove_urls: bool = True,
                 remove_mentions: bool = True,
                 keep_hashtags: bool = True,
                 remove_emojis: bool = False,
                 lowercase: bool = True):
        """
        Initialize preprocessor with cleaning options.

        Args:
            normalize_chars: Normalize Arabic character variants
            remove_diacritics: Remove Arabic diacritics (tashkeel)
            remove_tatweel: Remove tatweel characters
            remove_repeated: Reduce repeated characters to max 2
            remove_urls: Remove URLs
            remove_mentions: Remove @mentions
            keep_hashtags: Keep hashtag text (removes # symbol)
            remove_emojis: Remove emojis (keep by default for sentiment)
            lowercase: Convert English to lowercase
        """
        self.normalize_chars = normalize_chars
        self.remove_diacritics = remove_diacritics
        self.remove_tatweel = remove_tatweel
        self.remove_repeated = remove_repeated
        self.remove_urls = remove_urls
        self.remove_mentions = remove_mentions
        self.keep_hashtags = keep_hashtags
        self.remove_emojis = remove_emojis
        self.lowercase = lowercase

    def clean(self, text: Optional[str]) -> str:
        """
        Clean and preprocess Arabic text.

        Args:
            text: Raw input text

        Returns:
            Cleaned and normalized text
        """
        if not text:
            return ""

        # Normalize unicode
        text = unicodedata.normalize('NFKC', text)

        # Remove URLs
        if self.remove_urls:
            text = self.URL_PATTERN.sub(' ', text)

        # Remove mentions
        if self.remove_mentions:
            text = self.MENTION_PATTERN.sub(' ', text)

        # Handle hashtags
        if self.keep_hashtags:
            text = self.HASHTAG_PATTERN.sub(r'\1', text)
        else:
            text = self.HASHTAG_PATTERN.sub(' ', text)

        # Remove emojis
        if self.remove_emojis:
            text = self.EMOJI_PATTERN.sub(' ', text)

        # Remove diacritics
        if self.remove_diacritics:
            text = self.ARABIC_DIACRITICS.sub('', text)

        # Remove tatweel
        if self.remove_tatweel:
            text = text.replace(self.TATWEEL, '')

        # Normalize Arabic characters
        if self.normalize_chars:
            for old, new in self.NORMALIZE_MAP.items():
                text = text.replace(old, new)

        # Reduce repeated characters
        if self.remove_repeated:
            text = self.REPEATED_CHARS.sub(r'\1\1', text)

        # Remove extra punctuation
        text = self.PUNCT_PATTERN.sub(' ', text)

        # Lowercase English
        if self.lowercase:
            text = text.lower()

        # Clean whitespace
        text = ' '.join(text.split())

        return text.strip()

    def detect_dialect(self, text: str) -> str:
        """
        Detect Arabic dialect from text using lexical markers.

        Args:
            text: Cleaned Arabic text

        Returns:
            Dialect code: 'egyptian', 'gulf', 'levantine', 'maghrebi', 'msa'
        """
        # Clean text first if not already cleaned
        clean_text = self.clean(text) if text else ""

        # Dialect markers (common words/phrases)
        markers = {
            'egyptian': ['ده', 'دي', 'ازاي', 'كده', 'عايز', 'زي', 'إيه', 'ليه', 'بتاع', 'أنتي', 'إنتوا'],
            'gulf': ['شلون', 'حيل', 'وايد', 'زين', 'يعطيك', 'هالحين', 'مو', 'شفيك', 'يبيله'],
            'levantine': ['شو', 'هيك', 'كتير', 'منيح', 'يسلمو', 'ليش', 'هلق', 'بدي', 'متل'],
            'maghrebi': ['واش', 'كيفاش', 'بزاف', 'مزيان', 'هادشي', 'ديال', 'اش', 'علاش']
        }

        # Count matches per dialect
        scores = {}
        for dialect, words in markers.items():
            scores[dialect] = sum(1 for w in words if w in clean_text)

        # Return dialect with highest score, or MSA if no matches
        max_dialect = max(scores, key=scores.get)
        return max_dialect if scores[max_dialect] > 0 else 'msa'
