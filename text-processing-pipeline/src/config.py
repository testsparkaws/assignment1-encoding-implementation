"""
Configuration and Constants
Centralized configuration for the text processing pipeline
"""

# File Paths
DATA_DIR = "data"
CSV_OUTPUT_PATH = f"{DATA_DIR}/processed_reviews.csv"
OHE_OUTPUT_PATH = f"{DATA_DIR}/ohe_encodings.npy"
BOW_OUTPUT_PATH = f"{DATA_DIR}/bow_encodings.npy"
TFIDF_OUTPUT_PATH = f"{DATA_DIR}/tfidf_encodings.npy"
REPORT_PATH = f"{DATA_DIR}/REPORT.txt"

# Scraping Configuration
MIN_REVIEWS = 100
MAX_REVIEWS = 500
SCRAPE_TIMEOUT = 10  # seconds
REQUEST_DELAY = 2.0  # seconds between requests

# Text Cleaning Configuration
REMOVE_URLS = True
REMOVE_EMAILS = True
REMOVE_SPECIAL_CHARS = True
LOWERCASE = True
REMOVE_STOPWORDS = True

# Encoding Configuration
MAX_FEATURES = 500  # Maximum vocabulary size
MIN_DF = 1  # Minimum document frequency
MAX_DF = 0.95  # Maximum document frequency (as percentage)
VECTORIZER_TOKEN_PATTERN = r'\b\w+\b'

# TF-IDF Configuration
TFIDF_NORM = 'l2'  # Normalization: 'l1', 'l2', or None
TFIDF_SUBLINEAR = True  # Apply sublinear term frequency scaling

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Visualization Configuration
FIGURE_SIZE = (12, 6)
PLOT_STYLE = 'fivethirtyeight'
PLOT_PALETTE = "husl"

# Stopwords Configuration
# Set to None to use NLTK English stopwords
# Or provide a custom set of stopwords
CUSTOM_STOPWORDS = None

# Other Configuration
RANDOM_SEED = 42
NUMPY_RANDOM_SEED = 42

# Default Parameters for Classes
DEFAULT_ENCODER_MAX_FEATURES = 500
DEFAULT_BOW_MAX_FEATURES = None
DEFAULT_TFIDF_MAX_FEATURES = None

# Processing Batch Size for Large Datasets
BATCH_SIZE = 1000  # Number of documents to process at once

# Feature Extraction Settings
MIN_WORD_LENGTH = 1  # Minimum characters in a word
MAX_WORD_LENGTH = float('inf')  # Maximum characters in a word

# OHE Configuration
OHE_BINARY_OUTPUT = True  # Whether to output binary (0/1) or counts

# BoW Configuration
BOW_MIN_FREQUENCY = 1  # Minimum count for a word to appear
BOW_MAX_FREQUENCY = float('inf')  # Maximum count

# Sample Data Configuration
USE_DEMO_DATA = True  # Set to False to use real scraping
DEMO_SAMPLE_SIZE = 150  # Number of demo samples to generate

# Output Configuration
SAVE_INTERMEDIATE_RESULTS = True  # Save outputs after each step
COMPRESSION = 'gzip'  # Compression for NPY files: None, 'gzip'

# Reporting Configuration
GENERATE_REPORT = True
REPORT_INCLUDE_SAMPLES = True
NUM_SAMPLE_REVIEWS = 5
NUM_TOP_TERMS = 10

# Validation Configuration
VALIDATE_DATA = True
CHECK_DUPLICATES = True
REMOVE_DUPLICATES = True

# Performance Configuration
USE_SPARSE_MATRICES = True  # Use sparse matrices for large datasets
PARALLEL_PROCESSING = True
N_JOBS = -1  # -1 means using all processors

# API Configuration (for scraping)
USER_AGENT_ROTATION = True
USE_PROXY = False
PROXY_LIST = []  # List of proxies if USE_PROXY is True

# Database Configuration (optional)
USE_DATABASE = False
DATABASE_URL = None  # e.g., 'sqlite:///reviews.db'

# API Rate Limiting
RATE_LIMIT_REQUESTS = 10
RATE_LIMIT_PERIOD = 60  # seconds

# Encoding Method Selection
METHODS_TO_APPLY = ['ohe', 'bow', 'tfidf']  # Which methods to apply

# Vector Similarity Configuration (for comparison)
SIMILARITY_THRESHOLD = 0.8  # For clustering similar encodings

# Error Handling
HANDLE_MISSING_VALUES = True
FILL_MISSING_STRATEGY = 'drop'  # 'drop', 'zero', or 'mean'

# Testing Configuration
TEST_SIZE = 0.2  # Train-test split ratio
RANDOM_STATE = 42

# Default Encoding Methods
DEFAULT_VECTORIZER_SETTINGS = {
    'max_features': MAX_FEATURES,
    'min_df': MIN_DF,
    'max_df': MAX_DF,
    'lowercase': LOWERCASE,
    'token_pattern': VECTORIZER_TOKEN_PATTERN,
}

# System Configuration
VERBOSE = 1  # 0: Silent, 1: Normal, 2: Verbose
DEVELOPMENT_MODE = True  # Enable extra logging and debugging


# Utility Functions for Config

def get_config(key, default=None):
    """Get configuration value by key"""
    return globals().get(key, default)


def set_config(key, value):
    """Set configuration value"""
    globals()[key] = value
    return value


def print_config():
    """Print all configuration values"""
    print("\n" + "="*70)
    print("CONFIGURATION SETTINGS")
    print("="*70)
    
    for key, value in sorted(globals().items()):
        if not key.startswith('_') and not callable(value):
            print(f"{key:40s} = {value}")
    
    print("="*70 + "\n")


if __name__ == "__main__":
    print_config()
