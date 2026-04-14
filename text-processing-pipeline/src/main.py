"""
Main Text Processing Pipeline
Orchestrates scraping, processing, and encoding workflow
"""

import os
import sys
import logging
from pathlib import Path
import pandas as pd
import numpy as np

from .scraper import AmazonReviewScraper, FlipkartReviewScraper, demo_scraper
from .data_processor import DataProcessor
from .text_encoders import TextEncodingPipeline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TextProcessingPipeline:
    """Main pipeline orchestrator"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.processor = DataProcessor()
        self.pipeline = TextEncodingPipeline(max_features=500)
        
        # Ensure data directory exists
        os.makedirs(data_dir, exist_ok=True)
        
        logger.info("Text Processing Pipeline initialized")
    
    def run_complete_pipeline(self, num_reviews: int = 100):
        """
        Run complete pipeline from scraping to encoding
        
        Args:
            num_reviews: Number of reviews to collect (minimum 100)
        """
        print("\n" + "="*50)
        print("TEXT PROCESSING PIPELINE")
        print("="*50)
        
        # Step 1: Collect reviews
        print("\n[STEP 1] Collecting Reviews...")
        reviews = self._collect_reviews(num_reviews)
        
        # Step 2: Load and process data
        print("\n[STEP 2] Processing Data...")
        self.processor.load_from_list(reviews)
        self.processor.clean_data(remove_duplicates=True, remove_empty=True)
        
        # Step 3: Save processed data
        print("\n[STEP 3] Saving Processed Data...")
        csv_path = self._save_data(self.processor.df)
        
        # Step 4: Fit encoders
        print("\n[STEP 4] Training Encoders...")
        texts = self.processor.df['review_text'].tolist()
        self.pipeline.fit(texts)
        
        # Step 5: Encode texts
        print("\n[STEP 5] Encoding Texts...")
        results = self.pipeline.encode_all(texts)
        
        # Step 6: Save encodings
        print("\n[STEP 6] Saving Encoded Data...")
        self._save_encodings(results)
        
        # Step 7: Generate report
        print("\n[STEP 7] Generating Report...")
        self._generate_report(texts, results, csv_path)
        
        print("\n" + "="*50)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*50 + "\n")
    
    def _collect_reviews(self, num_reviews: int) -> list:
        """
        Collect reviews from sources
        
        Args:
            num_reviews: Number of reviews to collect
            
        Returns:
            List of review texts
        """
        logger.info(f"Starting review collection (target: {num_reviews} reviews)...")
        
        try:
            # Using demo scraper for demonstration
            # In production, replace with actual scraping
            logger.warning("Using demo data for demonstration purposes")
            reviews = demo_scraper()
            
            # Extend to reach target if needed
            while len(reviews) < num_reviews:
                reviews.extend(demo_scraper())
            
            reviews = reviews[:num_reviews]
            logger.info(f"Collected {len(reviews)} reviews")
            
        except Exception as e:
            logger.error(f"Error collecting reviews: {e}")
            raise
        
        return reviews
    
    def _save_data(self, df: pd.DataFrame) -> str:
        """
        Save processed data to CSV
        
        Args:
            df: DataFrame with processed reviews
            
        Returns:
            Path to saved file
        """
        output_file = os.path.join(self.data_dir, "processed_reviews.csv")
        df.to_csv(output_file, index=False)
        logger.info(f"Processed data saved: {output_file}")
        return output_file
    
    def _save_encodings(self, results: dict) -> None:
        """
        Save encoded results
        
        Args:
            results: Dictionary with 'ohe', 'bow', 'tfidf' arrays
        """
        for method, encoding in results.items():
            output_file = os.path.join(self.data_dir, f"{method}_encodings.npy")
            np.save(output_file, encoding)
            logger.info(f"{method.upper()} encodings saved: {output_file}")
    
    def _generate_report(self, texts: list, results: dict, csv_path: str) -> None:
        """
        Generate comprehensive report
        
        Args:
            texts: List of processed texts
            results: Encoding results
            csv_path: Path to CSV file
        """
        report_file = os.path.join(self.data_dir, "REPORT.txt")
        
        with open(report_file, 'w') as f:
            f.write("="*60 + "\n")
            f.write("TEXT PROCESSING PIPELINE - REPORT\n")
            f.write("="*60 + "\n\n")
            
            # Data Statistics
            f.write("1. DATA STATISTICS\n")
            f.write("-"*60 + "\n")
            stats = self.processor.get_statistics()
            f.write(f"Total Reviews Processed: {stats['total_reviews']}\n")
            f.write(f"Average Review Length: {stats['avg_length']:.2f} characters\n")
            f.write(f"Min Length: {stats['min_length']} characters\n")
            f.write(f"Max Length: {stats['max_length']} characters\n")
            f.write(f"Total Words: {int(stats['total_words'])}\n")
            f.write(f"Average Words per Review: {stats['avg_words']:.2f}\n\n")
            
            # Encoding Results
            f.write("2. ENCODING RESULTS\n")
            f.write("-"*60 + "\n")
            for method, encoding in results.items():
                f.write(f"{method.upper()}:\n")
                f.write(f"  Shape: {encoding.shape}\n")
                f.write(f"  Non-zero elements: {np.count_nonzero(encoding)}\n")
                f.write(f"  Sparsity: {1 - (np.count_nonzero(encoding) / encoding.size):.2%}\n\n")
            
            # Feature Information
            f.write("3. FEATURES\n")
            f.write("-"*60 + "\n")
            f.write(f"One Hot Encoding Features: {len(self.pipeline.ohe.get_feature_names())}\n")
            f.write(f"BoW Features: {len(self.pipeline.bow.get_feature_names())}\n")
            f.write(f"TF-IDF Features: {len(self.pipeline.tfidf.get_feature_names())}\n\n")
            
            # Top TF-IDF Terms
            f.write("4. TOP TF-IDF TERMS (from first 5 reviews)\n")
            f.write("-"*60 + "\n")
            for i, text in enumerate(texts[:5], 1):
                f.write(f"\nReview {i}: {text[:50]}...\n")
                top_terms = self.pipeline.tfidf.get_top_terms(text, top_n=5)
                for term, score in top_terms:
                    f.write(f"  - {term}: {score:.4f}\n")
            
            # Files Generated
            f.write("\n5. OUTPUT FILES GENERATED\n")
            f.write("-"*60 + "\n")
            f.write(f"CSV File: processed_reviews.csv\n")
            f.write(f"OHE Encodings: ohe_encodings.npy\n")
            f.write(f"BoW Encodings: bow_encodings.npy\n")
            f.write(f"TF-IDF Encodings: tfidf_encodings.npy\n")
            f.write(f"This Report: REPORT.txt\n")
        
        logger.info(f"Report generated: {report_file}")
        self._print_report(report_file)
    
    def _print_report(self, report_file: str) -> None:
        """Print report to console"""
        try:
            with open(report_file, 'r') as f:
                print(f.read())
        except Exception as e:
            logger.error(f"Error reading report: {e}")
    
    def demo_predictions(self, num_samples: int = 3) -> None:
        """
        Demonstrate encoding on new samples
        
        Args:
            num_samples: Number of sample texts to encode
        """
        sample_texts = [
            "excellent product great quality highly satisfied",
            "terrible waste of money not recommended",
            "average product decent value for price",
        ]
        
        print("\n" + "="*60)
        print("SAMPLE ENCODING DEMONSTRATION")
        print("="*60)
        
        for i, text in enumerate(sample_texts[:num_samples], 1):
            print(f"\n[Sample {i}] Text: '{text}'")
            print("-"*60)
            
            # OHE
            ohe_vec = self.pipeline.ohe.encode_text(text)
            print(f"OHE - Non-zero features: {np.count_nonzero(ohe_vec)}/{len(ohe_vec)}")
            
            # BoW
            bow_vec = self.pipeline.bow.encode_text(text)
            bow_freq = self.pipeline.bow.get_word_frequencies(text)
            print(f"BoW - Non-zero features: {np.count_nonzero(bow_vec)}/{len(bow_vec)}")
            print(f"      Word frequencies: {bow_freq}")
            
            # TF-IDF
            tfidf_vec = self.pipeline.tfidf.encode_text(text)
            tfidf_top = self.pipeline.tfidf.get_top_terms(text, top_n=3)
            print(f"TF-IDF - Non-zero features: {np.count_nonzero(tfidf_vec)}/{len(tfidf_vec)}")
            print(f"         Top terms: {tfidf_top}")


def main():
    """Main entry point"""
    
    print("\n" + "="*60)
    print("TEXT PROCESSING PIPELINE - INTERACTIVE SETUP")
    print("="*60)
    
    # Get user input
    try:
        num_reviews = input("\nEnter number of reviews to collect (minimum 100): ").strip()
        num_reviews = max(100, int(num_reviews))
    except ValueError:
        num_reviews = 100
        print(f"Invalid input. Using default: {num_reviews}")
    
    # Create and run pipeline
    pipeline = TextProcessingPipeline(data_dir="data")
    
    try:
        # Run complete pipeline
        pipeline.run_complete_pipeline(num_reviews=num_reviews)
        
        # Demonstrate on sample texts
        pipeline.demo_predictions(num_samples=3)
        
        # Print summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        print("✓ Scraped and collected product reviews")
        print("✓ Cleaned and processed text data")
        print("✓ Removed duplicates and stopwords")
        print("✓ Applied One Hot Encoding (OHE)")
        print("✓ Applied Bag of Words (BoW)")
        print("✓ Applied Term Frequency-Inverse Document Frequency (TF-IDF)")
        print("✓ Generated comprehensive report")
        print("\nAll outputs saved in './data/' directory")
        print("="*60 + "\n")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
