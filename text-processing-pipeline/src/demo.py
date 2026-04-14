"""
Quick Demo Script
Demonstrates all features without full pipeline
"""

import os
import sys
import numpy as np
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from scraper import demo_scraper
from data_processor import DataProcessor
from text_encoders import TextEncodingPipeline


def demo_everything():
    """Quick demonstration of all features"""
    
    print("\n" + "="*70)
    print("TEXT PROCESSING PIPELINE - QUICK DEMO")
    print("="*70)
    
    # ==== STEP 1: COLLECT SAMPLE REVIEWS ====
    print("\n[STEP 1] Collecting Sample Reviews...")
    print("-" * 70)
    
    reviews = demo_scraper()
    print(f"✓ Collected {len(reviews)} sample reviews\n")
    
    for i, review in enumerate(reviews[:3], 1):
        print(f"  {i}. {review}")
    
    # ==== STEP 2: PROCESS DATA ====
    print("\n[STEP 2] Processing Data...")
    print("-" * 70)
    
    processor = DataProcessor()
    processor.load_from_list(reviews)
    
    print(f"Original reviews: {processor.original_count}")
    print(f"Sample raw review: '{reviews[0]}'")
    
    processor.clean_data()
    
    print(f"Processed reviews: {processor.processed_count}")
    print(f"Sample cleaned review: '{processor.df.iloc[0]['review_text']}'")
    
    # ==== STEP 3: DATA STATISTICS ====
    print("\n[STEP 3] Data Statistics...")
    print("-" * 70)
    
    processor.print_statistics()
    
    # ==== STEP 4: INITIALIZE ENCODING PIPELINE ====
    print("\n[STEP 4] Training Encoders...")
    print("-" * 70)
    
    texts = processor.df['review_text'].tolist()
    
    pipeline = TextEncodingPipeline(max_features=500)
    pipeline.fit(texts)
    
    print(f"✓ One Hot Encoding: {len(pipeline.ohe.vocabulary)} unique words")
    print(f"✓ Bag of Words: {len(pipeline.bow.vocabulary)} features")
    print(f"✓ TF-IDF: {len(pipeline.tfidf.vocabulary)} features")
    
    # ==== STEP 5: ENCODE ALL TEXTS ====
    print("\n[STEP 5] Encoding All Texts...")
    print("-" * 70)
    
    results = pipeline.encode_all(texts)
    
    print(f"One Hot Encoding shape: {results['ohe'].shape}")
    print(f"  → Sparsity: {(1 - np.count_nonzero(results['ohe']) / results['ohe'].size):.2%}")
    
    print(f"Bag of Words shape: {results['bow'].shape}")
    print(f"  → Sparsity: {(1 - np.count_nonzero(results['bow']) / results['bow'].size):.2%}")
    
    print(f"TF-IDF shape: {results['tfidf'].shape}")
    print(f"  → Sparsity: {(1 - np.count_nonzero(results['tfidf']) / results['tfidf'].size):.2%}")
    
    # ==== STEP 6: DETAILED ENCODING COMPARISON ====
    print("\n[STEP 6] Detailed Encoding Comparison")
    print("-" * 70)
    
    sample_text = texts[0]
    print(f"\nSample Text: '{sample_text}'\n")
    
    # One Hot Encoding
    ohe_vec = pipeline.ohe.encode_text(sample_text)
    print("ONE HOT ENCODING:")
    print(f"  Vector length: {len(ohe_vec)}")
    print(f"  Non-zero values: {np.count_nonzero(ohe_vec)}")
    print(f"  First 10 values: {ohe_vec[:10]}")
    
    # Bag of Words
    bow_vec = pipeline.bow.encode_text(sample_text)
    bow_freqs = pipeline.bow.get_word_frequencies(sample_text)
    print("\nBAG OF WORDS:")
    print(f"  Vector length: {len(bow_vec)}")
    print(f"  Non-zero values: {np.count_nonzero(bow_vec)}")
    print(f"  Word frequencies: {bow_freqs}")
    print(f"  First 10 values: {bow_vec[:10]}")
    
    # TF-IDF
    tfidf_vec = pipeline.tfidf.encode_text(sample_text)
    top_terms = pipeline.tfidf.get_top_terms(sample_text, top_n=5)
    print("\nTF-IDF:")
    print(f"  Vector length: {len(tfidf_vec)}")
    print(f"  Non-zero values: {np.count_nonzero(tfidf_vec)}")
    print(f"  Top 5 terms:")
    for term, score in top_terms:
        print(f"    - {term}: {score:.4f}")
    print(f"  First 10 values: {tfidf_vec[:10]}")
    
    # ==== STEP 7: MULTIPLE SAMPLES COMPARISON ====
    print("\n[STEP 7] Encoding Multiple Samples")
    print("-" * 70)
    
    for i, text in enumerate(texts[:3], 1):
        print(f"\n  Sample {i}: '{text[:40]}...'")
        bow_freqs = pipeline.bow.get_word_frequencies(text)
        top_terms = pipeline.tfidf.get_top_terms(text, top_n=3)
        print(f"    BoW frequencies: {bow_freqs}")
        print(f"    Top 3 TF-IDF terms: {top_terms}")
    
    # ==== STEP 8: SAVE DATA ====
    print("\n[STEP 8] Saving Processed Data...")
    print("-" * 70)
    
    os.makedirs("demo_output", exist_ok=True)
    
    # Save CSV
    csv_file = "demo_output/sample_reviews.csv"
    processor.save_to_csv(csv_file)
    print(f"✓ Saved CSV: {csv_file}")
    
    # Save encodings
    np.save("demo_output/ohe_demo.npy", results['ohe'])
    np.save("demo_output/bow_demo.npy", results['bow'])
    np.save("demo_output/tfidf_demo.npy", results['tfidf'])
    print(f"✓ Saved OHE encodings: demo_output/ohe_demo.npy")
    print(f"✓ Saved BoW encodings: demo_output/bow_demo.npy")
    print(f"✓ Saved TF-IDF encodings: demo_output/tfidf_demo.npy")
    
    # ==== FINAL SUMMARY ====
    print("\n" + "="*70)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    print("\n✓ Data Processing: Loaded, cleaned, and deduped")
    print("✓ One Hot Encoding: Binary word presence representation")
    print("✓ Bag of Words: Word frequency counting")
    print("✓ TF-IDF: Term importance scoring")
    print("✓ Output Files: Saved in demo_output/")
    
    print("\n" + "="*70 + "\n")


def interactive_encoding():
    """Interactive encoding demonstration"""
    
    print("\n" + "="*70)
    print("INTERACTIVE ENCODING DEMO")
    print("="*70)
    
    # Prepare sample data
    sample_reviews = [
        "excellent product good quality",
        "terrible quality waste of money",
        "average product decent price",
        "amazing best purchase ever",
        "poor design bad materials"
    ]
    
    # Train encoders
    pipeline = TextEncodingPipeline(max_features=50)
    pipeline.fit(sample_reviews)
    
    print("\nEncode your own text! (Type 'quit' to exit)\n")
    
    while True:
        user_text = input("Enter text to encode: ").strip()
        
        if user_text.lower() == 'quit':
            print("Exiting...")
            break
        
        if not user_text:
            continue
        
        # Encode
        print("\n" + "-"*70)
        print(f"Input: '{user_text}'")
        print("-"*70)
        
        # Preprocess like training data
        processed_text = DataProcessor.clean_text(user_text)
        processed_text = DataProcessor.remove_stopwords(processed_text)
        
        print(f"Processed: '{processed_text}'")
        
        # BoW
        bow_vec = pipeline.bow.encode_text(processed_text)
        bow_freqs = pipeline.bow.get_word_frequencies(processed_text)
        print(f"\nBag of Words:")
        print(f"  Non-zero features: {np.count_nonzero(bow_vec)}")
        print(f"  Word frequencies: {bow_freqs}")
        
        # TF-IDF
        tfidf_top = pipeline.tfidf.get_top_terms(processed_text, top_n=3)
        print(f"\nTF-IDF Top Terms:")
        for term, score in tfidf_top:
            print(f"  - {term}: {score:.4f}")
        
        print()


def comparison_demo():
    """Compare encoding methods side by side"""
    
    print("\n" + "="*70)
    print("ENCODING COMPARISON DEMO")
    print("="*70)
    
    test_texts = [
        "great excellent amazing fantastic",
        "terrible awful horrible bad",
        "ok average decent fair"
    ]
    
    pipeline = TextEncodingPipeline(max_features=100)
    pipeline.fit(test_texts)
    
    print("\nMethod Comparison:")
    print("-"*70)
    
    for i, text in enumerate(test_texts, 1):
        print(f"\nText {i}: '{text}'")
        print("  " + "-"*66)
        
        ohe_vec = pipeline.ohe.encode_text(text)
        bow_vec = pipeline.bow.encode_text(text)
        tfidf_vec = pipeline.tfidf.encode_text(text)
        
        print(f"  ONE HOT ENCODING:    {np.count_nonzero(ohe_vec):3d} non-zero features")
        print(f"  BAG OF WORDS:        {np.count_nonzero(bow_vec):3d} non-zero features")
        print(f"  TF-IDF:              {np.count_nonzero(tfidf_vec):3d} non-zero features")
        
        bow_freqs = pipeline.bow.get_word_frequencies(text)
        if bow_freqs:
            print(f"  BoW word count:      {bow_freqs}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Text Processing Pipeline Demo")
    parser.add_argument('--demo', action='store_true', help='Run full demo')
    parser.add_argument('--interactive', action='store_true', help='Interactive encoding')
    parser.add_argument('--compare', action='store_true', help='Compare encoding methods')
    parser.add_argument('--all', action='store_true', help='Run all demos')
    
    args = parser.parse_args()
    
    if args.all or args.demo or (not args.interactive and not args.compare):
        demo_everything()
    
    if args.all or args.compare:
        comparison_demo()
    
    if args.all or args.interactive:
        interactive_encoding()
