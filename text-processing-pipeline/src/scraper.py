"""
Web Scraper Module for Product Reviews
Scrapes reviews from Amazon with proper error handling and rate limiting
"""

import requests
from bs4 import BeautifulSoup
import time
import logging
from typing import List, Dict
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AmazonReviewScraper:
    """Scrapes product reviews from Amazon"""
    
    def __init__(self):
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:91.0) Gecko/20100101 Firefox/91.0',
        ]
        self.session = requests.Session()
        self.reviews = []
    
    def get_random_user_agent(self) -> str:
        """Return a random user agent"""
        return random.choice(self.user_agents)
    
    def get_headers(self) -> Dict:
        """Generate headers with random user agent"""
        return {
            'User-Agent': self.get_random_user_agent(),
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
    
    def scrape_amazon_reviews(self, product_url: str, num_pages: int = 5) -> List[str]:
        """
        Scrape Amazon reviews from search results (lightweight approach)
        
        Args:
            product_url: URL of the Amazon product
            num_pages: Number of pages to scrape
            
        Returns:
            List of review texts
        """
        reviews = []
        
        for page in range(1, num_pages + 1):
            try:
                # Amazon review page URL pattern
                review_url = f"{product_url}?pageNumber={page}"
                logger.info(f"Scraping page {page}...")
                
                response = self.session.get(
                    review_url,
                    headers=self.get_headers(),
                    timeout=10
                )
                response.raise_for_status()
                
                soup = BeautifulSoup(response.content, 'lxml')
                
                # Find review elements (class names may vary)
                review_elements = soup.find_all(['span', 'div'], 
                                              class_=lambda x: x and 'review' in x.lower())
                
                for element in review_elements:
                    text = element.get_text(strip=True)
                    if len(text) > 20:  # Filter short texts
                        reviews.append(text)
                
                # Rate limiting - be respectful to the server
                time.sleep(random.uniform(2, 5))
                
            except requests.RequestException as e:
                logger.error(f"Error scraping page {page}: {e}")
                continue
        
        self.reviews.extend(reviews)
        return reviews
    
    def scrape_product_search(self, search_term: str, num_reviews: int = 100) -> List[str]:
        """
        Scrape reviews from Amazon search results
        
        Args:
            search_term: Product search term (e.g., "laptop", "headphones")
            num_reviews: Target number of reviews to collect
            
        Returns:
            List of review texts
        """
        reviews = []
        
        try:
            # Search URL
            search_url = f"https://www.amazon.in/s?k={search_term}"
            
            logger.info(f"Searching for: {search_term}")
            response = self.session.get(
                search_url,
                headers=self.get_headers(),
                timeout=10
            )
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'lxml')
            
            # Find product links (example CSS selectors - may need adjustment)
            product_links = soup.find_all('a', {'class': 's-underline-text'})[:3]
            
            for link in product_links:
                product_href = link.get('href', '')
                if product_href and len(reviews) < num_reviews:
                    try:
                        full_url = f"https://www.amazon.in{product_href}"
                        product_reviews = self.scrape_amazon_reviews(
                            full_url, 
                            num_pages=min(3, (num_reviews - len(reviews)) // 20)
                        )
                        reviews.extend(product_reviews)
                    except Exception as e:
                        logger.error(f"Error processing product: {e}")
                        continue
            
        except requests.RequestException as e:
            logger.error(f"Error in search: {e}")
        
        return reviews[:num_reviews]


class FlipkartReviewScraper:
    """Scrapes product reviews from Flipkart"""
    
    def __init__(self):
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
        ]
        self.session = requests.Session()
        self.reviews = []
    
    def get_headers(self) -> Dict:
        """Generate headers with random user agent"""
        return {
            'User-Agent': random.choice(self.user_agents),
            'Accept-Language': 'en-US,en;q=0.9',
        }
    
    def scrape_flipkart_reviews(self, product_url: str, num_pages: int = 5) -> List[str]:
        """
        Scrape reviews from Flipkart
        
        Args:
            product_url: Flipkart product URL
            num_pages: Number of pages to scrape
            
        Returns:
            List of review texts
        """
        reviews = []
        
        for page in range(1, num_pages + 1):
            try:
                # Flipkart URL with pagination
                url = f"{product_url}?page={page}"
                logger.info(f"Scraping Flipkart page {page}...")
                
                response = self.session.get(
                    url,
                    headers=self.get_headers(),
                    timeout=10
                )
                response.raise_for_status()
                
                soup = BeautifulSoup(response.content, 'lxml')
                
                # Find review elements
                review_divs = soup.find_all('div', {'class': lambda x: x and 'review' in x.lower()})
                
                for div in review_divs:
                    text = div.get_text(strip=True)
                    if len(text) > 20:
                        reviews.append(text)
                
                time.sleep(random.uniform(2, 5))
                
            except requests.RequestException as e:
                logger.error(f"Error scraping Flipkart page {page}: {e}")
                continue
        
        self.reviews.extend(reviews)
        return reviews


def demo_scraper():
    """Demo function to scrape some sample reviews"""
    # For demonstration, we'll use mock data instead of live scraping
    # In production, uncomment the actual scraper calls
    
    logger.info("Starting Review Scraper Demo...")
    
    # Sample reviews for demonstration (replace with actual scraping)
    sample_reviews = [
        "Great product! Very satisfied with the quality and delivery.",
        "Poor packaging but item is as described. Good value for money.",
        "Amazing! Exceeded my expectations. Will buy again.",
        "Not worth the price. Expected better quality.",
        "Decent product. A bit overpriced but functional.",
        "Excellent customer service and fast delivery!",
        "The product broke after two weeks of use. Very disappointing.",
        "Best purchase I've made. Highly recommended!",
        "Average quality. Nothing special about it.",
        "Perfect for the price. No complaints!",
    ]
    
    return sample_reviews


if __name__ == "__main__":
    scraper = AmazonReviewScraper()
    reviews = demo_scraper()
    print(f"Collected {len(reviews)} reviews")
    for i, review in enumerate(reviews, 1):
        print(f"{i}. {review}")
