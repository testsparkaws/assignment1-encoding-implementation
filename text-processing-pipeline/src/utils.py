"""
Utility Functions
Helper utilities for the text processing pipeline
"""

import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class FileManager:
    """Manages file operations"""
    
    @staticmethod
    def ensure_directory(path: str) -> str:
        """
        Ensure directory exists
        
        Args:
            path: Directory path
            
        Returns:
            Path if exists, creates if not
        """
        os.makedirs(path, exist_ok=True)
        return path
    
    @staticmethod
    def list_files(directory: str, extension: str = None) -> List[str]:
        """
        List files in directory
        
        Args:
            directory: Directory path
            extension: File extension filter (e.g., '.csv')
            
        Returns:
            List of file paths
        """
        files = []
        if os.path.isdir(directory):
            for file in os.listdir(directory):
                if extension is None or file.endswith(extension):
                    files.append(os.path.join(directory, file))
        return files
    
    @staticmethod
    def get_file_size(file_path: str) -> str:
        """
        Get human-readable file size
        
        Args:
            file_path: Path to file
            
        Returns:
            Size string (e.g., '2.5 MB')
        """
        size = os.path.getsize(file_path)
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f"{size:.2f} {unit}"
            size /= 1024
        return f"{size:.2f} TB"


class DataAnalyzer:
    """Analyzes text data"""
    
    @staticmethod
    def analyze_vocabulary(texts: List[str]) -> Dict:
        """
        Analyze vocabulary statistics
        
        Args:
            texts: List of texts
            
        Returns:
            Dictionary with vocabulary stats
        """
        all_words = []
        word_freq = {}
        
        for text in texts:
            words = text.split()
            all_words.extend(words)
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'total_words': len(all_words),
            'unique_words': len(word_freq),
            'avg_words_per_text': len(all_words) / len(texts) if texts else 0,
            'most_common_words': sorted_words[:10],
            'least_common_words': sorted_words[-10:],
            'max_word_frequency': max(word_freq.values()) if word_freq else 0,
            'min_word_frequency': min(word_freq.values()) if word_freq else 0,
        }
    
    @staticmethod
    def analyze_text_lengths(texts: List[str]) -> Dict:
        """
        Analyze text length statistics
        
        Args:
            texts: List of texts
            
        Returns:
            Dictionary with length stats
        """
        lengths = [len(text) for text in texts]
        
        return {
            'min_length': min(lengths),
            'max_length': max(lengths),
            'avg_length': np.mean(lengths),
            'median_length': np.median(lengths),
            'std_dev': np.std(lengths),
            'total_chars': sum(lengths),
        }
    
    @staticmethod
    def analyze_encoding_efficiency(encodings: Dict[str, np.ndarray]) -> Dict:
        """
        Analyze encoding efficiency (sparsity, density, etc)
        
        Args:
            encodings: Dictionary with encoding matrices
            
        Returns:
            Efficiency metrics
        """
        results = {}
        
        for method, matrix in encodings.items():
            non_zero = np.count_nonzero(matrix)
            total = matrix.size
            sparsity = 1 - (non_zero / total)
            
            results[method] = {
                'shape': matrix.shape,
                'non_zero_elements': non_zero,
                'total_elements': total,
                'sparsity_percentage': sparsity * 100,
                'avg_non_zero_per_sample': non_zero / matrix.shape[0],
                'memory_mb': matrix.nbytes / (1024 * 1024),
            }
        
        return results
    
    @staticmethod
    def compare_texts(texts: List[str]) -> pd.DataFrame:
        """
        Create comparison dataframe of texts
        
        Args:
            texts: List of texts
            
        Returns:
            DataFrame with text analysis
        """
        data = []
        for i, text in enumerate(texts):
            data.append({
                'index': i,
                'text': text,
                'length': len(text),
                'word_count': len(text.split()),
                'unique_words': len(set(text.split())),
            })
        
        return pd.DataFrame(data)


class EncodingComparator:
    """Compares different encoding methods"""
    
    @staticmethod
    def compare_dimension_reduction(encodings: Dict[str, np.ndarray]) -> Dict:
        """
        Compare how much each encoding reduces dimensionality
        
        Args:
            encodings: Dictionary with encoding matrices
            
        Returns:
            Comparison statistics
        """
        results = {}
        
        baseline_size = encodings[list(encodings.keys())[0]].shape[1]
        
        for method, matrix in encodings.items():
            features = matrix.shape[1]
            reduction = (1 - features / baseline_size) * 100
            
            results[method] = {
                'num_features': features,
                'reduction_from_baseline': f"{reduction:.2f}%",
                'avg_info_per_feature': np.sum(np.count_nonzero(matrix, axis=0) > 0) / features,
            }
        
        return results
    
    @staticmethod
    def similarity_between_encodings(enc1: np.ndarray, enc2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two encoding vectors
        
        Args:
            enc1: First encoding vector
            enc2: Second encoding vector
            
        Returns:
            Cosine similarity score (0-1)
        """
        # Normalize vectors
        enc1_norm = enc1 / (np.linalg.norm(enc1) + 1e-9)
        enc2_norm = enc2 / (np.linalg.norm(enc2) + 1e-9)
        
        # Calculate cosine similarity
        similarity = np.dot(enc1_norm, enc2_norm)
        return float(similarity)


class ReportGenerator:
    """Generates analysis reports"""
    
    @staticmethod
    def generate_summary_report(
        texts: List[str],
        encodings: Dict[str, np.ndarray],
        output_file: str = None
    ) -> str:
        """
        Generate comprehensive summary report
        
        Args:
            texts: List of texts
            encodings: Dictionary with encoding matrices
            output_file: Optional file to save report
            
        Returns:
            Report as string
        """
        
        vocab_stats = DataAnalyzer.analyze_vocabulary(texts)
        length_stats = DataAnalyzer.analyze_text_lengths(texts)
        efficiency_stats = DataAnalyzer.analyze_encoding_efficiency(encodings)
        
        report = []
        report.append("="*70)
        report.append("TEXT PROCESSING PIPELINE ANALYSIS REPORT")
        report.append("="*70)
        
        report.append("\n1. DATASET OVERVIEW")
        report.append("-"*70)
        report.append(f"Total texts: {len(texts)}")
        report.append(f"Total words: {vocab_stats['total_words']}")
        report.append(f"Unique words: {vocab_stats['unique_words']}")
        report.append(f"Average words per text: {vocab_stats['avg_words_per_text']:.2f}")
        
        report.append("\n2. TEXT LENGTH STATISTICS")
        report.append("-"*70)
        report.append(f"Min length: {length_stats['min_length']} characters")
        report.append(f"Max length: {length_stats['max_length']} characters")
        report.append(f"Average length: {length_stats['avg_length']:.2f} characters")
        report.append(f"Median length: {length_stats['median_length']:.2f} characters")
        report.append(f"Std deviation: {length_stats['std_dev']:.2f}")
        
        report.append("\n3. VOCABULARY ANALYSIS")
        report.append("-"*70)
        report.append(f"Max word frequency: {vocab_stats['max_word_frequency']}")
        report.append(f"Min word frequency: {vocab_stats['min_word_frequency']}")
        report.append(f"\nTop 10 most common words:")
        for word, freq in vocab_stats['most_common_words']:
            report.append(f"  {word:20s}: {freq}")
        
        report.append("\n4. ENCODING EFFICIENCY")
        report.append("-"*70)
        for method, stats in efficiency_stats.items():
            report.append(f"\n{method.upper()}:")
            report.append(f"  Matrix shape: {stats['shape']}")
            report.append(f"  Non-zero elements: {stats['non_zero_elements']}")
            report.append(f"  Sparsity: {stats['sparsity_percentage']:.2f}%")
            report.append(f"  Avg non-zero per sample: {stats['avg_non_zero_per_sample']:.2f}")
            report.append(f"  Memory usage: {stats['memory_mb']:.2f} MB")
        
        report.append("\n" + "="*70)
        
        report_str = "\n".join(report)
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(report_str)
            logger.info(f"Report saved to {output_file}")
        
        return report_str


def demo_utilities():
    """Demonstrate utility functions"""
    
    from .scraper import demo_scraper
    from .text_encoders import TextEncodingPipeline
    
    print("\n" + "="*70)
    print("UTILITIES DEMONSTRATION")
    print("="*70)
    
    # Get sample texts
    texts = demo_scraper()
    
    # Analyze vocabulary
    print("\n[1] Vocabulary Analysis")
    print("-"*70)
    vocab_stats = DataAnalyzer.analyze_vocabulary(texts)
    print(f"Total words: {vocab_stats['total_words']}")
    print(f"Unique words: {vocab_stats['unique_words']}")
    print(f"Top 5 words: {vocab_stats['most_common_words'][:5]}")
    
    # Analyze lengths
    print("\n[2] Text Length Analysis")
    print("-"*70)
    length_stats = DataAnalyzer.analyze_text_lengths(texts)
    print(f"Min length: {length_stats['min_length']}")
    print(f"Max length: {length_stats['max_length']}")
    print(f"Average: {length_stats['avg_length']:.2f}")
    
    # Create encodings
    pipeline = TextEncodingPipeline()
    pipeline.fit(texts)
    encodings = pipeline.encode_all(texts)
    
    # Analyze encoding efficiency
    print("\n[3] Encoding Efficiency")
    print("-"*70)
    efficiency = DataAnalyzer.analyze_encoding_efficiency(encodings)
    for method, stats in efficiency.items():
        print(f"\n{method.upper()}:")
        print(f"  Sparsity: {stats['sparsity_percentage']:.2f}%")
        print(f"  Memory: {stats['memory_mb']:.2f} MB")
    
    # Generate report
    print("\n[4] Generating Report")
    print("-"*70)
    FileManager.ensure_directory("util_output")
    report = ReportGenerator.generate_summary_report(
        texts,
        encodings,
        output_file="util_output/analysis_report.txt"
    )
    
    print(report)


if __name__ == "__main__":
    demo_utilities()
