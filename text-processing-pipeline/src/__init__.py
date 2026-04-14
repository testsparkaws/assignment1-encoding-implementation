"""
Text Processing Pipeline Package
A comprehensive pipeline for scraping, processing, and encoding product reviews
"""

__version__ = "1.0.0"
__author__ = "Text Processing Team"

from .config import *
from .data_processor import DataProcessor
from .scraper import AmazonReviewScraper, FlipkartReviewScraper, demo_scraper
from .text_encoders import (
    OneHotEncoder,
    BagOfWords,
    TFIDFEncoder,
    TextEncodingPipeline
)
from .main import TextProcessingPipeline

__all__ = [
    'TextProcessingPipeline',
    'DataProcessor',
    'AmazonReviewScraper',
    'FlipkartReviewScraper',
    'demo_scraper',
    'OneHotEncoder',
    'BagOfWords',
    'TFIDFEncoder',
    'TextEncodingPipeline',
]
