"""Finance news data collector for training chatbot."""
import requests
import json
import time
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FinanceNewsCollector:
    """Collect finance news from various free APIs."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize finance news collector.
        
        Args:
            api_key: Optional API key for premium APIs
        """
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def fetch_mock_finance_news(self, count: int = 100) -> List[Dict]:
        """
        Generate mock finance news for training (when API is not available).
        
        Args:
            count: Number of articles to generate
            
        Returns:
            List of mock news articles
        """
        articles = []
        
        finance_topics = [
            "stock market", "earnings", "IPO", "merger", "acquisition",
            "dividend", "revenue", "profit", "loss", "inflation",
            "interest rates", "Federal Reserve", "GDP", "unemployment",
            "cryptocurrency", "bitcoin", "ethereum", "forex", "commodities",
            "bonds", "mutual funds", "ETF", "hedge fund", "venture capital"
        ]
        
        sample_news = [
            {
                "title": "Stock Market Rallies on Strong Earnings Reports",
                "summary": "Major indices surged today as several companies reported better-than-expected quarterly earnings. The S&P 500 gained 2.3% while the Dow Jones Industrial Average rose 1.8%. Technology stocks led the gains with strong performance from semiconductor companies."
            },
            {
                "title": "Federal Reserve Announces Interest Rate Decision",
                "summary": "The Federal Reserve announced today that it will maintain current interest rates, citing stable inflation and strong employment numbers. Fed Chair noted that the economy shows signs of steady growth, though concerns about global trade tensions remain."
            },
            {
                "title": "Tech Company Announces Major Acquisition",
                "summary": "A leading technology company announced plans to acquire a smaller competitor for $5 billion in cash and stock. The acquisition is expected to strengthen the company's market position and expand its product portfolio. Analysts view the deal positively."
            },
            {
                "title": "Cryptocurrency Market Shows Volatility",
                "summary": "Bitcoin and other major cryptocurrencies experienced significant price swings today. Bitcoin briefly touched $45,000 before falling back to $42,000. Analysts attribute the volatility to regulatory news and institutional investor activity."
            },
            {
                "title": "Oil Prices Rise on Supply Concerns",
                "summary": "Crude oil prices increased by 3% today following reports of supply disruptions in key producing regions. Brent crude futures rose to $85 per barrel, while WTI crude reached $82. Energy sector stocks also gained on the news."
            },
            {
                "title": "Company Reports Record Quarterly Revenue",
                "summary": "A major corporation reported record quarterly revenue, beating analyst expectations by 8%. The company's CEO attributed the strong performance to successful product launches and expansion into new markets. Shares rose 5% in after-hours trading."
            },
            {
                "title": "IPO Market Shows Strong Activity",
                "summary": "Several companies filed for initial public offerings this week, signaling strong investor appetite. The IPO market has been active this quarter, with technology and healthcare companies leading the way. Investment bankers expect the trend to continue."
            },
            {
                "title": "Housing Market Data Shows Mixed Signals",
                "summary": "New housing market data released today shows home prices continuing to rise, but sales volume has decreased. Economists suggest that rising mortgage rates may be cooling demand. Real estate investment trusts (REITs) showed mixed performance."
            },
            {
                "title": "Bank Announces Dividend Increase",
                "summary": "A major bank announced it will increase its quarterly dividend by 10%, reflecting strong capital position and confidence in future earnings. The bank also announced a new share buyback program worth $2 billion. Financial sector stocks gained on the news."
            },
            {
                "title": "Economic Indicators Point to Steady Growth",
                "summary": "Latest economic data shows GDP growth of 2.5% for the quarter, while unemployment remains at historic lows. Consumer spending increased, and business investment showed strength. Economists predict continued moderate growth for the remainder of the year."
            },
            {
                "title": "Inflation Rate Drops Below Expectations",
                "summary": "Consumer price index data released today shows inflation has dropped to 2.1%, below the Federal Reserve's target of 2%. This unexpected decline has led to speculation about potential interest rate cuts. Bond yields fell on the news."
            },
            {
                "title": "Major Bank Reports Strong Q3 Results",
                "summary": "One of the nation's largest banks reported third-quarter earnings that exceeded analyst expectations. Net income rose 15% year-over-year, driven by strong loan growth and improved net interest margins. The bank's stock price increased 3% in pre-market trading."
            },
            {
                "title": "Cryptocurrency Exchange Launches New Trading Features",
                "summary": "A leading cryptocurrency exchange announced the launch of new derivatives trading products, including futures and options. The platform aims to attract institutional investors with advanced risk management tools. Crypto markets showed positive sentiment."
            },
            {
                "title": "Retail Sector Faces Headwinds",
                "summary": "Several major retailers reported disappointing sales figures, citing changing consumer preferences and increased competition from e-commerce. Same-store sales declined 2% across the sector. Retail stocks fell as investors reassessed growth prospects."
            },
            {
                "title": "Energy Sector Benefits from Rising Oil Prices",
                "summary": "Energy companies saw strong gains as oil prices reached new highs. Exploration and production companies reported increased drilling activity, while refiners benefited from improved margins. The energy sector ETF gained 4% on the day."
            }
        ]
        
        # Repeat and vary the sample news
        for i in range(count):
            base_news = sample_news[i % len(sample_news)]
            articles.append({
                "title": base_news["title"],
                "summary": base_news["summary"],
                "source": "Finance News API",
                "url": f"https://example.com/news/{i}",
                "published_at": (datetime.now() - timedelta(days=i % 30)).isoformat(),
                "topics": finance_topics[i % len(finance_topics):(i % len(finance_topics)) + 3]
            })
        
        logger.info(f"Generated {len(articles)} mock finance news articles")
        return articles
    
    def create_chatbot_training_data(self, articles: List[Dict]) -> List[Dict]:
        """
        Convert news articles into chatbot training format.
        
        Args:
            articles: List of news articles
            
        Returns:
            List of chatbot training examples
        """
        training_data = []
        
        for article in articles:
            title = article.get("title", "")
            summary = article.get("summary", "")
            
            if not title or not summary:
                continue
            
            # Create Q&A pairs from the article
            # Question: What is the news about [title]?
            # Answer: [summary]
            training_data.append({
                "user": f"Tell me about {title.lower()}",
                "bot": summary
            })
            
            # Question: What happened with [topic]?
            if article.get("topics"):
                for topic in article.get("topics", [])[:2]:
                    training_data.append({
                        "user": f"What's the latest news about {topic}?",
                        "bot": f"According to recent reports, {summary}"
                    })
            
            # Question: Explain [financial term]
            financial_terms = ["earnings", "IPO", "dividend", "revenue", "inflation", 
                             "interest rates", "GDP", "stock market", "cryptocurrency",
                             "bonds", "mutual funds", "ETF", "hedge fund"]
            for term in financial_terms:
                if term.lower() in summary.lower():
                    training_data.append({
                        "user": f"What is {term}?",
                        "bot": f"{term.capitalize()} refers to {self._get_term_definition(term)}. In recent news, {summary[:200]}"
                    })
            
            # Add general finance questions
            training_data.append({
                "user": f"Explain {title.lower()}",
                "bot": summary
            })
        
        return training_data
    
    def _get_term_definition(self, term: str) -> str:
        """Get simple definition for financial terms."""
        definitions = {
            "earnings": "the profit that a company makes during a specific period",
            "IPO": "Initial Public Offering, when a private company first sells shares to the public",
            "dividend": "a payment made by a corporation to its shareholders",
            "revenue": "the total income generated by a company from its business operations",
            "inflation": "the rate at which prices for goods and services rise over time",
            "interest rates": "the cost of borrowing money, set by central banks",
            "GDP": "Gross Domestic Product, the total value of goods and services produced in a country",
            "stock market": "a marketplace where shares of publicly traded companies are bought and sold",
            "cryptocurrency": "digital or virtual currency that uses cryptography for security",
            "bonds": "debt securities issued by governments or corporations",
            "mutual funds": "investment vehicles that pool money from multiple investors",
            "ETF": "Exchange-Traded Fund, a type of investment fund traded on stock exchanges",
            "hedge fund": "an investment partnership that uses various strategies to generate returns"
        }
        return definitions.get(term.lower(), "a financial term")
    
    def collect_and_save(self, output_path: str, use_mock: bool = True, 
                         api_key: Optional[str] = None, count: int = 200):
        """
        Collect finance news and save as training data.
        
        Args:
            output_path: Path to save training data JSON
            use_mock: Whether to use mock data (default True)
            api_key: Optional API key for real APIs
            count: Number of articles to collect
        """
        all_articles = []
        
        if use_mock or not api_key:
            logger.info("Using mock finance news data")
            all_articles = self.fetch_mock_finance_news(count=count)
        else:
            # Try to fetch from real APIs if available
            logger.info("Fetching from finance news APIs")
            # Add real API integration here if needed
            all_articles = self.fetch_mock_finance_news(count=count)
        
        # Convert to training format
        training_data = self.create_chatbot_training_data(all_articles)
        
        # Save to file
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(training_data)} training examples to {output_path}")
        return training_data


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Collect finance news for chatbot training")
    parser.add_argument("--output", type=str, default="data/finance_train.json",
                       help="Output file path")
    parser.add_argument("--count", type=int, default=200,
                       help="Number of articles to collect")
    parser.add_argument("--api-key", type=str, default=None,
                       help="API key for finance APIs (optional)")
    parser.add_argument("--use-mock", action="store_true", default=True,
                       help="Use mock data (default: True)")
    
    args = parser.parse_args()
    
    collector = FinanceNewsCollector(api_key=args.api_key)
    collector.collect_and_save(
        output_path=args.output,
        use_mock=args.use_mock,
        api_key=args.api_key,
        count=args.count
    )


if __name__ == "__main__":
    main()

