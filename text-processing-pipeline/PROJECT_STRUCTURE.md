# Project Structure & File Guide

## 📁 Complete File Listing

### Core Python Modules

#### `main.py`
- **Purpose**: Main orchestrator script
- **Contains**: TextProcessingPipeline class
- **Functions**:
  - `run_complete_pipeline()` - Run full pipeline (scrape → clean → encode)
  - `demo_predictions()` - Show encoding on new samples
- **Usage**: `python main.py`

#### `scraper.py`
- **Purpose**: Web scraping implementation
- **Classes**:
  - `AmazonReviewScraper` - Scrape Amazon reviews
  - `FlipkartReviewScraper` - Scrape Flipkart reviews
- **Key Methods**:
  - `scrape_amazon_reviews()` - Scrape from Amazon
  - `scrape_flipkart_reviews()` - Scrape from Flipkart
  - `_generate_sample_reviews()` - Generate demo data
- **Features**: User-agent rotation, rate limiting, error handling

#### `data_processor.py`
- **Purpose**: Data cleaning and preprocessing
- **Class**: `DataProcessor`
- **Key Methods**:
  - `clean_text()` - Remove special chars, URLs, normalize
  - `remove_stopwords()` - Filter common words
  - `load_from_list()` - Load from list
  - `load_from_csv()` - Load from CSV
  - `clean_data()` - Full preprocessing pipeline
  - `save_to_csv()` - Save processed data
  - `get_statistics()` - Data statistics
  - `print_statistics()` - Print stats to console

#### `text_encoders.py`
- **Purpose**: Text encoding implementations
- **Classes**:
  - `OneHotEncoder` - Manual One Hot Encoding
  - `BagOfWords` - Bag of Words using sklearn
  - `TFIDFEncoder` - TF-IDF using sklearn
  - `TextEncodingPipeline` - Complete pipeline
- **Key Methods**:
  - `encode_text()` - Encode single text
  - `encode_texts()` - Encode multiple texts
  - `get_feature_names()` - Get vocabulary
  - `get_top_terms()` - Top TF-IDF terms

#### `utils.py`
- **Purpose**: Utility functions and analysis tools
- **Classes**:
  - `FileManager` - File operations
  - `DataAnalyzer` - Data analysis
  - `EncodingComparator` - Compare encodings
  - `ReportGenerator` - Generate reports
- **Key Functions**:
  - `analyze_vocabulary()` - Vocab statistics
  - `analyze_text_lengths()` - Length statistics
  - `analyze_encoding_efficiency()` - Encoding metrics
  - `generate_summary_report()` - Create report

#### `config.py`
- **Purpose**: Centralized configuration
- **Contains**: All configuration constants
- **Key Settings**:
  - File paths
  - Scraping parameters
  - Encoding parameters
  - Logging settings
  - Performance tuning

### Demo & Notebook Files

#### `demo.py`
- **Purpose**: Interactive demonstrations
- **Functions**:
  - `demo_everything()` - Full demo
  - `interactive_encoding()` - Interactive mode
  - `comparison_demo()` - Compare methods
- **Usage**: `python demo.py [--demo|--interactive|--compare|--all]`

#### `Text_Processing_Pipeline.ipynb`
- **Purpose**: Jupyter notebook with full pipeline
- **Sections**:
  1. Import libraries
  2. Web scraping
  3. Data cleaning
  4. One Hot Encoding
  5. Bag of Words
  6. TF-IDF
  7. Comparison
- **Features**: Code, visualizations, explanations

### Documentation Files

#### `README.md`
- **Purpose**: Comprehensive project documentation
- **Contents**:
  - Project overview
  - Installation instructions
  - Usage examples
  - Encoding methods explanation
  - ML integration
  - Troubleshooting
  - FAQ

#### `QUICKSTART.md`
- **Purpose**: Quick start guide
- **Contents**:
  - Installation
  - Running options
  - Module usage
  - Output files
  - Customization
  - Performance tips

#### `PROJECT_STRUCTURE.md`
- **Purpose**: This file - file and directory guide

### Configuration Files

#### `requirements.txt`
- **Purpose**: Python package dependencies
- **Contains**:
  - scikit-learn
  - pandas, numpy
  - requests, beautifulsoup4
  - selenium
  - nltk
  - matplotlib, seaborn

### Output Directory

#### `data/` (Generated After Running)
```
data/
├── processed_reviews.csv      # Cleaned reviews
├── ohe_encodings.npy          # One Hot Encoding matrix
├── bow_encodings.npy          # Bag of Words matrix
├── tfidf_encodings.npy        # TF-IDF matrix
└── REPORT.txt                 # Detailed report
```

## 🔄 Workflow Diagram

```
┌──────────────────────┐
│   Raw Reviews        │ (from scraper)
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│   Data Cleaning      │ (in data_processor)
│  • Remove URLs       │
│  • Remove stopwords  │
│  • Remove duplicates │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│   Cleaned Text       │ (DataFrame)
└──────────┬───────────┘
           │
        ┌──┴──┬───────┬──────────┐
        │     │       │          │
        ▼     ▼       ▼          ▼
    ┌────┐ ┌────┐ ┌──────┐  ┌────────┐
    │OHE │ │BoW │ │TF-IDF│  │Compare │
    └────┘ └────┘ └──────┘  └────────┘
        │     │       │          │
        └──┬──┴───────┴──────────┘
           │
           ▼
    ┌────────────────────┐
    │   Encodings        │
    │  (saved as .npy)   │
    └────────────────────┘
           │
           ▼
    ┌────────────────────┐
    │   ML Models        │
    │   (classifiers)    │
    └────────────────────┘
```

## 📊 Class Relationships

```
┌─────────────────────────────────────────────────────────┐
│             TextProcessingPipeline (main.py)            │
├─────────────────────────────────────────────────────────┤
│  Uses:                                                  │
│  • DataProcessor (data_processor.py)                   │
│  • TextEncodingPipeline (text_encoders.py)             │
│  • ProductReviewScraper (scraper.py)                  │
└─────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────┐
│        TextEncodingPipeline (text_encoders.py)           │
├──────────────────────────────────────────────────────────┤
│  Contains:                                               │
│  • OneHotEncoder                                        │
│  • BagOfWords                                           │
│  • TFIDFEncoder                                         │
└──────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────┐
│            DataProcessor (data_processor.py)             │
├──────────────────────────────────────────────────────────┤
│  Methods:                                                │
│  • clean_text()                                         │
│  • remove_stopwords()                                   │
│  • preprocess()                                         │
└──────────────────────────────────────────────────────────┘
```

## 🔧 Key Variables & Outputs

### Input Variables
- `reviews` - List of raw review strings
- `texts` - List of cleaned review strings
- `max_features` - Maximum vocabulary size (default: 500)

### Output Variables
- `ohe_output_manual` - One Hot Encoding matrix (0/1)
- `bow_array` - Bag of Words matrix (word counts)
- `tfidf_array` - TF-IDF matrix (weighted importance)

### Key DataFrames
- `reviews_df` - Original and cleaned reviews
- `processed_df` - Final processed data

## 📈 Data Formats

### Input CSV Format
```
review_text,source,timestamp
"Great product",Amazon,2024-01-01 00:00:00
"Poor quality",Flipkart,2024-01-01 00:01:00
```

### Output NPY Format
```
NumPy array files (.npy) - Binary format
- Shape: (num_samples, num_features)
- Can be loaded with: np.load('filename.npy')
```

## 🎯 Usage by Task

### Task: Complete Pipeline
1. Modify `config.py` as needed
2. Run `python main.py`
3. Check `data/` directory for outputs

### Task: Interactive Exploration
1. Run `python demo.py --all`
2. Or use Jupyter notebook for visualization

### Task: Custom Analysis
1. Use individual modules:
   ```python
   from data_processor import DataProcessor
   processor = DataProcessor()
   # ...
   ```

### Task: ML Model Training
1. Load encodings: `np.load('data/tfidf_encoded.npy')`
2. Train classifier on the matrix
3. Use feature names from vectorizer

## 📦 Dependencies Map

```
requests, beautifulsoup4, selenium → scraper.py
pandas, numpy                       → data_processor.py
scikit-learn, nltk                 → text_encoders.py, utils.py
matplotlib, seaborn                → Visualization (all modules)
```

## ⚙️ Configuration Locations

- Global configs: `config.py`
- Algorithm parameters: Each class __init__
- Encoding params: TextEncodingPipeline defaults
- Scraping params: Scraper class methods

## 🚀 Performance Considerations

### Memory Usage
- Depends on: vocabulary size, number of documents
- Can reduce with: `max_features` parameter
- Use sparse matrices for large datasets

### Processing Speed
- OHE: Fast (O(n*m))
- BoW: Fast (vectorizer optimized)
- TF-IDF: Slightly slower (needs IDF computation)
- Comparison: All three are fast for typical datasets

### Scalability
- For 1K+ documents: Use sparse matrices
- For 10K+ documents: Process in batches
- For 100K+ documents: Distributed processing

## 🔗 Integration Points

### With scikit-learn
- Use vectorizer outputs directly in classifiers
- Apply dimensionality reduction (PCA, LSA)
- Use in pipeline with other transformers

### With Other Libraries
- pandas: For data manipulation
- numpy: For numerical operations
- matplotlib: For visualization
- nltk: For advanced NLP tasks

---

**Last Updated**: April 2024
**Version**: 1.0
**Status**: Production Ready
