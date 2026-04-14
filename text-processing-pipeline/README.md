# Text Processing Pipeline for Product Reviews

A comprehensive Python-based pipeline for scraping, processing, and encoding product reviews using One Hot Encoding, Bag of Words, and TF-IDF techniques.

## 📋 Project Overview

This project implements a complete text processing pipeline that:
- **Scrapes** real-world product reviews from Amazon and Flipkart
- **Cleans** and preprocesses text data (removing duplicates, stopwords, special characters)
- **Encodes** text using three different methods:
  - **One Hot Encoding (OHE)**: Binary representation of words
  - **Bag of Words (BoW)**: Word frequency counting
  - **TF-IDF**: Term importance weighting
- **Stores** processed data and encodings in CSV and NumPy formats

## 📦 Requirements

- Python 3.8+
- Dependencies listed in `requirements.txt`

## 🚀 Installation

1. Clone/download this project:
```bash
cd text-processing-pipeline
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Install Firefox or Chrome for Selenium-based scraping:
```bash
# For Firefox: Download GeckoDriver
# For Chrome: Download ChromeDriver
```

## 📂 Project Structure

```
text-processing-pipeline/
├── main.py                 # Main orchestrator script
├── scraper.py             # Web scraping modules
├── data_processor.py      # Data cleaning and preprocessing
├── text_encoders.py       # OHE, BoW, TF-IDF implementations
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── data/                 # Output directory
    ├── processed_reviews.csv      # Cleaned reviews
    ├── ohe_encodings.npy          # One Hot Encodings
    ├── bow_encodings.npy          # Bag of Words encodings
    ├── tfidf_encodings.npy        # TF-IDF encodings
    └── REPORT.txt                 # Detailed report
```

## 🔧 Usage

### Basic Usage (Run Complete Pipeline)

```bash
python main.py
```

When prompted, enter the number of reviews to collect (minimum 100).

### Modular Usage

#### 1. Scraping Reviews

```python
from scraper import AmazonReviewScraper, demo_scraper

# Using demo data (for development)
reviews = demo_scraper()

# Or use actual scraper
scraper = AmazonReviewScraper()
reviews = scraper.scrape_product_search("laptop", num_reviews=100)
```

#### 2. Processing Data

```python
from data_processor import DataProcessor

processor = DataProcessor()
processor.load_from_list(reviews)
processor.clean_data(remove_duplicates=True, remove_empty=True)
processor.save_to_csv("data/processed_reviews.csv")
processor.print_statistics()
```

#### 3. Encoding Text

```python
from text_encoders import TextEncodingPipeline

pipeline = TextEncodingPipeline(max_features=500)
pipeline.fit(texts)

# Get all encodings
results = pipeline.encode_all(texts)
# results = {'ohe': array, 'bow': array, 'tfidf': array}

# Encode single text
ohe_vector = pipeline.ohe.encode_text("great product")
bow_vector = pipeline.bow.encode_text("great product")
tfidf_vector = pipeline.tfidf.encode_text("great product")

# Get top TF-IDF terms
top_terms = pipeline.tfidf.get_top_terms("great product", top_n=5)
```

## 📊 Encoding Methods Explained

### One Hot Encoding (OHE)
- **Purpose**: Binary representation of word presence
- **Output**: 1 if word present, 0 if absent
- **Shape**: (num_samples, vocabulary_size)
- **Use Case**: Simple word presence tracking
- **Characteristics**: Sparse, binary matrices

```
Text: "great product"
Vocabulary: [amazing, broken, excellent, great, product, ...]
OHE:        [0,      0,       0,         1,     1,       ...]
```

### Bag of Words (BoW)
- **Purpose**: Count word frequencies in documents
- **Output**: Integer count of each word
- **Shape**: (num_samples, vocabulary_size)
- **Use Case**: Frequency-based text analysis
- **Characteristics**: Sparse, integer matrices

```
Text: "great product great quality"
BoW:  [great: 2, product: 1, quality: 1, ...]
```

### TF-IDF
- **Purpose**: Importance of words weighted by frequency and rarity
- **Formula**: TF-IDF(t,d) = TF(t,d) × IDF(t)
- **Shape**: (num_samples, vocabulary_size)
- **Use Case**: Feature extraction for ML models
- **Characteristics**: Normalized, sparse, float matrices

```
Text: "machine learning model"
TF-IDF: [machine: 0.45, learning: 0.38, model: 0.52, ...]
        (higher scores indicate more important terms)
```

## 📈 Data Processing Pipeline

1. **Text Cleaning**:
   - Convert to lowercase
   - Remove URLs and email addresses
   - Remove special characters
   - Remove extra whitespace

2. **Stopword Removal**:
   - Remove common words (the, a, and, etc.)
   - Customizable stopword lists

3. **Duplicate Removal**:
   - Identify and remove duplicate reviews

4. **Empty Text Removal**:
   - Remove reviews after cleaning if empty

## 📊 Output Files

### processed_reviews.csv
CSV file with cleaned review text
```
review_text
great product highly recommended
excellent quality amazing service
poor quality total waste
```

### XXX_encodings.npy
NumPy binary format files containing encoding matrices
- **ohe_encodings.npy**: One Hot Encoding (shape: n_samples × vocabulary)
- **bow_encodings.npy**: Bag of Words (shape: n_samples × vocabulary)
- **tfidf_encodings.npy**: TF-IDF (shape: n_samples × vocabulary)

### REPORT.txt
Comprehensive report including:
- Data statistics
- Encoding results and sparsity
- Feature information
- Top TF-IDF terms per sample
- Output files list

## 💡 Usage Examples

### Example 1: Load and Process CSV Data

```python
from data_processor import DataProcessor
from text_encoders import TextEncodingPipeline

processor = DataProcessor()
processor.load_from_csv("data/raw_reviews.csv")
processor.clean_data()

texts = processor.df['review_text'].tolist()

pipeline = TextEncodingPipeline()
pipeline.fit(texts)
encodings = pipeline.encode_all(texts)
```

### Example 2: Compare Encoding Methods

```python
text = "excellent product, highly recommended!"

# Try different encodings
ohe = pipeline.ohe.encode_text(text)
bow = pipeline.bow.encode_text(text)
tfidf = pipeline.tfidf.encode_text(text)

print(f"OHE non-zeros: {np.count_nonzero(ohe)}")
print(f"BoW non-zeros: {np.count_nonzero(bow)}")
print(f"TF-IDF non-zeros: {np.count_nonzero(tfidf)}")

# Show BoW word frequencies
print(pipeline.bow.get_word_frequencies(text))

# Show top TF-IDF terms
print(pipeline.tfidf.get_top_terms(text, top_n=5))
```

### Example 3: Statistics and Analysis

```python
from data_processor import DataProcessor

processor = DataProcessor()
processor.load_from_csv("data/processed_reviews.csv")

# Get statistics
stats = processor.get_statistics()
print(f"Total reviews: {stats['total_reviews']}")
print(f"Average length: {stats['avg_length']:.2f} chars")
print(f"Average words: {stats['avg_words']:.2f}")

# Show samples
processor.show_samples(n=10)
```

## 🔍 Scraping Considerations

### Ethical Web Scraping
- ✅ Respect robots.txt and terms of service
- ✅ Use reasonable delays between requests (2-5 seconds)
- ✅ Rotate user agents
- ✅ Identify your bot with proper headers
- ❌ Don't scrape restricted content
- ❌ Don't violate intellectual property rights

### Current Implementation
- Uses demo data for demonstration
- Includes placeholders for Amazon/Flipkart scraping
- Implement actual scraping based on your requirements

### To Enable Live Scraping

1. Update the `_collect_reviews` method in `main.py`
2. Use `AmazonReviewScraper` or `FlipkartReviewScraper` classes
3. Provide product URLs
4. Handle rate limiting and potential blocks

## 🛠️ Customization

### Change Maximum Features
```python
pipeline = TextEncodingPipeline(max_features=1000)  # Instead of default 500
```

### Use Custom Stopwords
```python
custom_stopwords = {'product', 'review', 'item'}
processor.remove_stopwords(text, custom_words=custom_stopwords)
```

### Modify Text Cleaning
Edit the `clean_text` method in `data_processor.py` to add/remove cleaning steps.

## 📊 Machine Learning Integration

Use the encoded data with ML models:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Get TF-IDF encodings
X = encodings['tfidf']
y = labels  # Your labels (e.g., sentiment)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
```

## ⚙️ Configuration

### Environment Variables
None required for basic usage

### Performance Tips
- Use `max_features` parameter to limit vocabulary size
- Increase `min_df` to filter rare words
- Use numpy memory mapping for large datasets
- Process data in batches for very large datasets

## 🐛 Troubleshooting

### Issue: "No module named 'selenium'"
```bash
pip install selenium webdriver-manager
```

### Issue: Scraper returns no data
- Check internet connection
- Verify website structure hasn't changed
- Add proper delays between requests
- Check if website blocks automated access

### Issue: Memory error with large datasets
- Reduce `max_features`
- Process in smaller batches
- Use sparse matrix formats

## 📝 Example Output

```
==============================================================
TEXT PROCESSING PIPELINE - REPORT
==============================================================

1. DATA STATISTICS
------
Total Reviews Processed: 102
Average Review Length: 85.34 characters
Min Length: 20 characters
Max Length: 245 characters
Total Words: 1,234
Average Words per Review: 12.09

2. ENCODING RESULTS
------
OHE:
  Shape: (102, 450)
  Non-zero elements: 1,224
  Sparsity: 99.40%

BOW:
  Shape: (102, 450)
  Non-zero elements: 1,234
  Sparsity: 99.38%

TFIDF:
  Shape: (102, 450)
  Non-zero elements: 1,234
  Sparsity: 99.38%
```

## 📚 References

- [Scikit-learn: Text Feature Extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [TF-IDF Explained](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [Natural Language Processing Basics](https://www.coursera.org/learn/natural-language-processing)

## ❓ FAQ

**Q: Can I scrape data from multiple websites?**
A: Yes, extend the `scraper.py` module with additional scraper classes.

**Q: How to handle non-English reviews?**
A: The pipeline works with any language. Modify stopwords for your language.

**Q: What's the ideal number of reviews?**
A: 100+ reviews recommended. More data = better feature extraction (1000+ ideal).

**Q: Which encoding method should I use?**
A: - OHE: Word presence only
- BoW: When frequency matters
- TF-IDF: Best for ML models (reduces importance of common words)

## 📄 License

This project is provided as-is for educational purposes.

## 👥 Contributing

Feel free to extend this project with:
- Additional scraping sources
- More text preprocessing methods
- Additional encoding techniques (Word2Vec, GloVe, BERT embeddings)
- Visualization tools
- Database integration

---

**Created**: April 2024
**Last Updated**: April 2024

For questions or issues, please refer to the code documentation and docstrings.
