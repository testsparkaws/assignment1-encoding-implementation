"""
Text Encoding Module
Implements One Hot Encoding, Bag of Words, and TF-IDF
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Set
import logging
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OneHotEncoder:
    """
    One Hot Encoding for categorical text data
    Converts words into binary vectors
    """
    
    def __init__(self):
        self.vocabulary = set()
        self.word_to_index = {}
        self.index_to_word = {}
    
    def build_vocabulary(self, texts: List[str]) -> Dict:
        """
        Build vocabulary from texts
        
        Args:
            texts: List of text strings
            
        Returns:
            Vocabulary mapping
        """
        for text in texts:
            words = text.split()
            self.vocabulary.update(words)
        
        # Create mappings
        self.word_to_index = {word: idx for idx, word in enumerate(sorted(self.vocabulary))}
        self.index_to_word = {idx: word for word, idx in self.word_to_index.items()}
        
        logger.info(f"Vocabulary built with {len(self.vocabulary)} unique words")
        return self.word_to_index
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode a single text using One Hot Encoding
        
        Args:
            text: Text to encode
            
        Returns:
            One hot encoded vector
        """
        vector = np.zeros(len(self.vocabulary))
        words = text.split()
        
        for word in words:
            if word in self.word_to_index:
                vector[self.word_to_index[word]] = 1
        
        return vector
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        Encode multiple texts
        
        Args:
            texts: List of texts to encode
            
        Returns:
            Matrix of one hot encoded vectors
        """
        encoded = np.array([self.encode_text(text) for text in texts])
        logger.info(f"Encoded {len(texts)} texts. Output shape: {encoded.shape}")
        return encoded
    
    def decode_vector(self, vector: np.ndarray) -> str:
        """
        Decode one hot vector back to text
        
        Args:
            vector: One hot encoded vector
            
        Returns:
            Reconstructed text
        """
        indices = np.where(vector == 1)[0]
        words = [self.index_to_word[idx] for idx in indices]
        return ' '.join(words)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names (words) in order"""
        return [self.index_to_word[i] for i in range(len(self.index_to_word))]


class BagOfWords:
    """
    Bag of Words (BoW) Encoder
    Counts word occurrences in each document
    """
    
    def __init__(self, max_features: int = None):
        self.max_features = max_features
        self.vectorizer = None
        self.vocabulary = {}
    
    def build_vocabulary(self, texts: List[str]) -> 'BagOfWords':
        """
        Build vocabulary using sklearn's CountVectorizer
        
        Args:
            texts: List of texts
            
        Returns:
            Self for chaining
        """
        self.vectorizer = CountVectorizer(
            max_features=self.max_features,
            min_df=1,
            max_df=0.95,
            lowercase=True,
            token_pattern=r'\b\w+\b'
        )
        
        self.vectorizer.fit(texts)
        self.vocabulary = self.vectorizer.vocabulary_
        
        logger.info(f"BoW vocabulary built with {len(self.vocabulary)} features")
        return self
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        Convert texts to BoW representation
        
        Args:
            texts: List of texts
            
        Returns:
            BoW matrix (sparse matrix converted to dense)
        """
        if self.vectorizer is None:
            raise ValueError("Vocabulary not built. Call build_vocabulary first.")
        
        bow_matrix = self.vectorizer.transform(texts)
        logger.info(f"Encoded {len(texts)} texts. Shape: {bow_matrix.shape}")
        
        return bow_matrix.toarray()
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode single text
        
        Args:
            text: Text to encode
            
        Returns:
            BoW vector
        """
        return self.encode_texts([text])[0]
    
    def get_feature_names(self) -> List[str]:
        """Get feature names (words) in order"""
        if self.vectorizer is None:
            return []
        return self.vectorizer.get_feature_names_out().tolist()
    
    def get_word_frequencies(self, text: str) -> Dict[str, int]:
        """
        Get word frequencies for a text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of word frequencies
        """
        vector = self.encode_text(text)
        features = self.get_feature_names()
        frequencies = {features[i]: int(count) for i, count in enumerate(vector) if count > 0}
        return frequencies


class TFIDFEncoder:
    """
    TF-IDF (Term Frequency - Inverse Document Frequency) Encoder
    Weighs term importance by frequency and documen occurrence
    """
    
    def __init__(self, max_features: int = None):
        self.max_features = max_features
        self.vectorizer = None
        self.vocabulary = {}
    
    def build_vocabulary(self, texts: List[str]) -> 'TFIDFEncoder':
        """
        Build TF-IDF vocabulary
        
        Args:
            texts: List of texts
            
        Returns:
            Self for chaining
        """
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=1,
            max_df=0.95,
            lowercase=True,
            token_pattern=r'\b\w+\b',
            norm='l2',  # L2 normalization
            sublinear_tf=True
        )
        
        self.vectorizer.fit(texts)
        self.vocabulary = self.vectorizer.vocabulary_
        
        logger.info(f"TF-IDF vocabulary built with {len(self.vocabulary)} features")
        return self
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        Convert texts to TF-IDF representation
        
        Args:
            texts: List of texts
            
        Returns:
            TF-IDF matrix
        """
        if self.vectorizer is None:
            raise ValueError("Vocabulary not built. Call build_vocabulary first.")
        
        tfidf_matrix = self.vectorizer.transform(texts)
        logger.info(f"Encoded {len(texts)} texts. Shape: {tfidf_matrix.shape}")
        
        return tfidf_matrix.toarray()
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode single text
        
        Args:
            text: Text to encode
            
        Returns:
            TF-IDF vector
        """
        return self.encode_texts([text])[0]
    
    def get_feature_names(self) -> List[str]:
        """Get feature names (words) in order"""
        if self.vectorizer is None:
            return []
        return self.vectorizer.get_feature_names_out().tolist()
    
    def get_top_terms(self, text: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top TF-IDF terms for a text
        
        Args:
            text: Input text
            top_n: Number of top terms to return
            
        Returns:
            List of (term, score) tuples sorted by score
        """
        vector = self.encode_text(text)
        features = self.get_feature_names()
        
        # Get indices of non-zero values sorted by value (descending)
        top_indices = np.argsort(vector)[-top_n:][::-1]
        
        top_terms = [(features[idx], float(vector[idx])) for idx in top_indices if vector[idx] > 0]
        return top_terms
    
    def get_idf_scores(self) -> Dict[str, float]:
        """
        Get IDF (Inverse Document Frequency) scores for all terms
        
        Returns:
            Dictionary of term -> IDF score
        """
        if self.vectorizer is None:
            return {}
        
        features = self.get_feature_names()
        idf_scores = self.vectorizer.idf_
        return {features[i]: float(idf_scores[i]) for i in range(len(features))}


class TextEncodingPipeline:
    """
    Complete text encoding pipeline
    Integrates OHE, BoW, and TF-IDF
    """
    
    def __init__(self, max_features: int = None):
        self.max_features = max_features
        self.ohe = OneHotEncoder()
        self.bow = BagOfWords(max_features=max_features)
        self.tfidf = TFIDFEncoder(max_features=max_features)
        self.results = {}
    
    def fit(self, texts: List[str]) -> 'TextEncodingPipeline':
        """
        Fit all encoders on the texts
        
        Args:
            texts: List of texts
            
        Returns:
            Self for chaining
        """
        logger.info("Fitting encoders...")
        
        self.ohe.build_vocabulary(texts)
        self.bow.build_vocabulary(texts)
        self.tfidf.build_vocabulary(texts)
        
        logger.info("All encoders fitted successfully")
        return self
    
    def encode_all(self, texts: List[str]) -> Dict[str, np.ndarray]:
        """
        Encode texts using all methods
        
        Args:
            texts: List of texts
            
        Returns:
            Dictionary with keys: 'ohe', 'bow', 'tfidf'
        """
        self.results = {
            'ohe': self.ohe.encode_texts(texts),
            'bow': self.bow.encode_texts(texts),
            'tfidf': self.tfidf.encode_texts(texts),
        }
        
        logger.info("Encoding completed for all methods")
        return self.results
    
    def compare_encodings(self, text: str):
        """
        Compare different encodings for a single text
        
        Args:
            text: Input text
        """
        print(f"\n=== Encoding Comparison for: '{text}' ===\n")
        
        # One Hot Encoding
        ohe_vector = self.ohe.encode_text(text)
        print(f"One Hot Encoding (first 10 features): {ohe_vector[:10]}")
        print(f"Shape: {ohe_vector.shape}, Non-zero: {np.count_nonzero(ohe_vector)}")
        
        # Bag of Words
        bow_vector = self.bow.encode_text(text)
        print(f"\nBag of Words (first 10 features): {bow_vector[:10]}")
        print(f"Shape: {bow_vector.shape}, Non-zero: {np.count_nonzero(bow_vector)}")
        
        # TF-IDF
        tfidf_vector = self.tfidf.encode_text(text)
        print(f"\nTF-IDF (first 10 features): {tfidf_vector[:10]}")
        print(f"Shape: {tfidf_vector.shape}, Non-zero: {np.count_nonzero(tfidf_vector)}")
        
        # Top TF-IDF terms
        top_terms = self.tfidf.get_top_terms(text, top_n=5)
        print(f"\nTop TF-IDF Terms: {top_terms}")


def demo_encoders():
    """Demo function to show encoding methods"""
    sample_texts = [
        "great product excellent quality highly recommended",
        "poor quality not worth the price disappointing",
        "amazing best purchase ever love it",
        "okay average nothing special decent",
        "terrible waste of money broken",
    ]
    
    print("=== Text Encoding Demo ===\n")
    
    # Create pipeline
    pipeline = TextEncodingPipeline(max_features=100)
    
    # Fit on sample texts
    pipeline.fit(sample_texts)
    
    # Encode all texts
    results = pipeline.encode_all(sample_texts)
    
    print(f"\nOne Hot Encoding shape: {results['ohe'].shape}")
    print(f"Bag of Words shape: {results['bow'].shape}")
    print(f"TF-IDF shape: {results['tfidf'].shape}")
    
    # Compare encodings for a sample text
    pipeline.compare_encodings(sample_texts[0])
    
    # Show word frequencies
    print(f"\n=== BoW Word Frequencies ===")
    frequencies = pipeline.bow.get_word_frequencies(sample_texts[0])
    print(f"Text: '{sample_texts[0]}'")
    for word, freq in sorted(frequencies.items(), key=lambda x: x[1], reverse=True):
        print(f"  {word}: {freq}")
    
    return pipeline


if __name__ == "__main__":
    demo_encoders()
