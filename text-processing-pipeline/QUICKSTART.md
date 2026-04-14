# Quick Start Guide - Text Processing Pipeline

## Installation

```bash
pip install -r requirements.txt
```

## Running the Pipeline

### Option 1: Full Automated Pipeline
```bash
python main.py
```

This runs the complete pipeline:
1. Scrapes reviews (using demo data)
2. Cleans and preprocesses
3. Applies all encodings
4. Generates report

### Option 2: Interactive Demo
```bash
python demo.py
```

This provides multiple demo modes:
```bash
python demo.py --demo          # Full demo
python demo.py --interactive   # Interactive encoding
python demo.py --compare       # Compare methods
python demo.py --all          # Run all demos
```

### Option 3: Jupyter Notebook
```bash
jupyter notebook Text_Processing_Pipeline.ipynb
```

This interactive notebook includes all sections with visualizations.

## Module Usage

### Using Individual Modules

#### 1. Scraping
```python
from scraper import AmazonReviewScraper, demo_scraper

# Get sample reviews
reviews = demo_scraper()

# Or use real scraper
scraper = AmazonReviewScraper()
reviews = scraper.scrape_product_search("laptop", num_reviews=100)
```

#### 2. Data Processing
```python
from data_processor import DataProcessor

processor = DataProcessor()
processor.load_from_list(reviews)
processor.clean_data()
processor.save_to_csv("processed_reviews.csv")
processor.print_statistics()
```

#### 3. Text Encoding
```python
from text_encoders import TextEncodingPipeline

pipeline = TextEncodingPipeline(max_features=500)
pipeline.fit(texts)

# Get all encodings
results = pipeline.encode_all(texts)

# Or individual encodings
ohe = pipeline.ohe.encode_text("great product")
bow = pipeline.bow.encode_text("great product")
tfidf = pipeline.tfidf.encode_text("great product")
```

#### 4. Utilities
```python
from utils import DataAnalyzer, FileManager, ReportGenerator

# Analyze vocabulary
vocab_stats = DataAnalyzer.analyze_vocabulary(texts)

# Generate report
report = ReportGenerator.generate_summary_report(texts, encodings)
```

## Project Structure

```
text-processing-pipeline/
├── main.py                          # Main orchestrator
├── scraper.py                       # Web scraping
├── data_processor.py                # Data cleaning
├── text_encoders.py                 # OHE, BoW, TF-IDF
├── demo.py                          # Interactive demos
├── utils.py                         # Utilities
├── Text_Processing_Pipeline.ipynb   # Jupyter notebook
├── requirements.txt                 # Dependencies
├── README.md                        # Full documentation
├── QUICKSTART.md                    # This file
└── data/                           # Output directory
    ├── processed_reviews.csv
    ├── ohe_encodings.npy
    ├── bow_encodings.npy
    ├── tfidf_encodings.npy
    └── REPORT.txt
```

## Output Files

| File | Type | Description |
|------|------|-------------|
| processed_reviews.csv | CSV | Cleaned review text |
| ohe_encodings.npy | NumPy | One Hot Encoding matrix |
| bow_encodings.npy | NumPy | Bag of Words matrix |
| tfidf_encodings.npy | NumPy | TF-IDF matrix |
| REPORT.txt | Text | Detailed analysis report |

## Loading Saved Encodings

```python
import numpy as np

# Load encodings
ohe_data = np.load('data/ohe_encodings.npy')
bow_data = np.load('data/bow_encodings.npy')
tfidf_data = np.load('data/tfidf_encodings.npy')

print(f"OHE shape: {ohe_data.shape}")
print(f"BoW shape: {bow_data.shape}")
print(f"TF-IDF shape: {tfidf_data.shape}")
```

## Using with Machine Learning

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Use TF-IDF for ML model
X = tfidf_data
y = labels  # Your labels

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
```

## Customization

### Change Vocabulary Size
```python
pipeline = TextEncodingPipeline(max_features=1000)  # Default: 500
```

### Modify Text Cleaning
Edit `DataProcessor.clean_text()` in `data_processor.py`

### Add Custom Stopwords
Edit `TextPreprocessor.__init__()` in `demo.py`

### Adjust Scraping Parameters
Modify scraper parameters in `scraper.py`

## Troubleshooting

### Issue: Memory Error
- Reduce `max_features`
- Process data in batches
- Use sparse matrix formats

### Issue: Slow Performance
- Reduce number of reviews
- Decrease `max_features`
- Use smaller `max_df`/`min_df` values

### Issue: Import Errors
```bash
pip install -r requirements.txt --upgrade
```

## Next Steps

1. **Live Scraping**: Implement actual Amazon/Flipkart scraping
2. **ML Model**: Train classifier on encoded features
3. **Visualization**: Create word clouds and embeddings
4. **Deployment**: Convert to production pipeline
5. **Optimization**: Fine-tune encoding parameters

## Performance Tips

- Use TF-IDF for ML models
- Limit vocabulary with `max_features`
- Remove very rare words with `min_df`
- Remove very common words with `max_df`
- Use sparse formats for large datasets

## Resources

- [Scikit-learn Text Processing](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [TF-IDF Wikipedia](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [Natural Language Processing](https://www.coursera.org/learn/natural-language-processing)

---

For detailed information, see [README.md](README.md)
