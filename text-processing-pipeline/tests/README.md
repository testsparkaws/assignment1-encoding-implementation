# Tests Directory

This directory is reserved for unit tests and integration tests for the Text Processing Pipeline project.

## Test Structure

```
tests/
├── test_data_processor.py       # Tests for DataProcessor
├── test_encoders.py             # Tests for encoding classes
├── test_scraper.py              # Tests for scraper
├── test_main.py                 # Tests for main pipeline
└── test_utils.py                # Tests for utility functions
```

## Running Tests

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_data_processor.py

# Run with coverage
python -m pytest --cov=src tests/
```

To add tests, install pytest:
```bash
pip install pytest pytest-cov
```
