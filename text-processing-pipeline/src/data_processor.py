"""
Data Processing Module
Cleans, preprocesses, and stores text data
"""

import pandas as pd
import re
import logging
from typing import List, Tuple
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataProcessor:
    """Handles data cleaning and preprocessing"""
    
    def __init__(self):
        self.df = None
        self.original_count = 0
        self.processed_count = 0
    
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep spaces and basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?\-]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    @staticmethod
    def remove_stopwords(text: str, custom_stopwords: set = None) -> str:
        """
        Remove common stopwords
        
        Args:
            text: Text to process
            custom_stopwords: Set of stopwords to remove
            
        Returns:
            Text with stopwords removed
        """
        if custom_stopwords is None:
            stopwords = {
                'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
                'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                'would', 'could', 'should', 'may', 'might', 'must', 'can', 'it',
            }
        else:
            stopwords = custom_stopwords
        
        words = text.split()
        filtered_words = [word for word in words if word not in stopwords]
        return ' '.join(filtered_words)
    
    def load_from_list(self, data: List[str]) -> pd.DataFrame:
        """
        Load data from a list of texts
        
        Args:
            data: List of review texts
            
        Returns:
            DataFrame with review_text column
        """
        self.df = pd.DataFrame({'review_text': data})
        self.original_count = len(self.df)
        logger.info(f"Loaded {self.original_count} reviews")
        return self.df
    
    def load_from_csv(self, file_path: str) -> pd.DataFrame:
        """
        Load data from CSV file
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            DataFrame
        """
        self.df = pd.read_csv(file_path)
        self.original_count = len(self.df)
        logger.info(f"Loaded {self.original_count} records from {file_path}")
        return self.df
    
    def clean_data(self, remove_duplicates: bool = True, remove_empty: bool = True) -> pd.DataFrame:
        """
        Clean and preprocess the data
        
        Args:
            remove_duplicates: Whether to remove duplicate reviews
            remove_empty: Whether to remove empty reviews
            
        Returns:
            Cleaned DataFrame
        """
        if self.df is None:
            logger.error("No data loaded. Call load_from_list or load_from_csv first.")
            return None
        
        # Apply text cleaning
        self.df['review_text'] = self.df['review_text'].apply(self.clean_text)
        
        # Remove stopwords
        self.df['review_text'] = self.df['review_text'].apply(self.remove_stopwords)
        
        # Remove empty reviews
        if remove_empty:
            self.df = self.df[self.df['review_text'].str.len() > 0]
            logger.info(f"Removed empty reviews. Remaining: {len(self.df)}")
        
        # Remove duplicates
        if remove_duplicates:
            self.df = self.df.drop_duplicates(subset=['review_text'])
            logger.info(f"Removed duplicates. Remaining: {len(self.df)}")
        
        self.processed_count = len(self.df)
        logger.info(f"Data cleaned. Original: {self.original_count}, Processed: {self.processed_count}")
        
        return self.df
    
    def save_to_csv(self, output_path: str) -> str:
        """
        Save processed data to CSV
        
        Args:
            output_path: Output file path
            
        Returns:
            Path to saved file
        """
        if self.df is None:
            logger.error("No data to save. Process data first.")
            return None
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        self.df.to_csv(output_path, index=False)
        logger.info(f"Data saved to {output_path}")
        
        return output_path
    
    def get_statistics(self) -> dict:
        """
        Get statistics about the processed data
        
        Returns:
            Dictionary with statistics
        """
        if self.df is None or len(self.df) == 0:
            return {}
        
        stats = {
            'total_reviews': len(self.df),
            'avg_length': self.df['review_text'].str.len().mean(),
            'min_length': self.df['review_text'].str.len().min(),
            'max_length': self.df['review_text'].str.len().max(),
            'total_words': self.df['review_text'].str.split().str.len().sum(),
            'avg_words': self.df['review_text'].str.split().str.len().mean(),
        }
        
        return stats
    
    def print_statistics(self):
        """Print data statistics"""
        stats = self.get_statistics()
        if stats:
            print("\n=== Data Statistics ===")
            print(f"Total Reviews: {stats['total_reviews']}")
            print(f"Avg Length: {stats['avg_length']:.2f} characters")
            print(f"Min Length: {stats['min_length']} characters")
            print(f"Max Length: {stats['max_length']} characters")
            print(f"Total Words: {int(stats['total_words'])}")
            print(f"Avg Words per Review: {stats['avg_words']:.2f}")
    
    def show_samples(self, n: int = 5):
        """
        Show sample reviews
        
        Args:
            n: Number of samples to show
        """
        if self.df is None or len(self.df) == 0:
            logger.warning("No data available")
            return
        
        print(f"\n=== Sample Reviews (first {n}) ===")
        for idx, row in self.df.head(n).iterrows():
            print(f"{idx + 1}. {row['review_text'][:100]}...")


def demo_processing():
    """Demo function to show data processing"""
    from .scraper import demo_scraper
    
    # Get sample reviews
    reviews = demo_scraper()
    
    # Create processor
    processor = DataProcessor()
    
    # Load data
    processor.load_from_list(reviews)
    
    # Clean data
    processor.clean_data()
    
    # Show statistics and samples
    processor.print_statistics()
    processor.show_samples()
    
    return processor


if __name__ == "__main__":
    processor = demo_processing()
    
    # Save processed data
    output_path = "data/processed_reviews.csv"
    processor.save_to_csv(output_path)
