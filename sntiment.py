import requests
from bs4 import BeautifulSoup
import os
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# --- SETUP: Ensure NLTK and VADER Lexicon are available ---
# This block attempts to load the lexicon and downloads it if it's missing,
# which fixes the 'LookupError' you were experiencing.
try:
    # Try to load VADER; if not found, it will raise a LookupError
    # We use VaderConstants to check for the file without fully initializing SID.
    _ = nltk.sentiment.vader.VaderConstants()
except LookupError:
    print("VADER lexicon not found. Attempting to download...")
    # This line requires an internet connection for the first run
    nltk.download('vader_lexicon')
    print("Download complete. Initializing Sentiment Analyzer.")

# Initialize the VADER Analyzer object. This is your local sentiment model.
sid = SentimentIntensityAnalyzer()
# ---------------------------------------------------------------------------------

SCRAPE_URL = "https://www.metalbook.com/blogs/"


def scrape_metalbook_news():
    """
    Scrapes all headline and summary text from Metalbook Blogs page.
    Returns a LIST of unique text snippets for material-specific sentiment analysis.
    """
    print("1. 📡 Fetching raw material news from Metalbook Blogs...")

    try:
        # Use a real-looking User-Agent to avoid simple bot blocking
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        response = requests.get(SCRAPE_URL, headers=headers, timeout=15)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"❌ ERROR: Connection Failed. The website may be temporarily blocking access. ({e})")
        return []  # Return empty list on failure

    soup = BeautifulSoup(response.text, "html.parser")
    all_news_text = []

    # Find common elements that hold main blog content (titles and paragraphs)
    content_elements = soup.find_all(['h1', 'h2', 'h3', 'p', 'a'])

    # Extract and clean text from the elements
    for el in content_elements:
        text = el.get_text(strip=True)
        # Filter out very short text (like navigation links or single words) and common non-news phrases
        if text and len(text) > 30 and 'home' not in text.lower() and 'privacy' not in text.lower():
            all_news_text.append(text)

    # Use a Set to ensure unique items before returning
    unique_news_text = list(set(all_news_text))

    if not unique_news_text:
        print("⚠️ Warning: Scrape succeeded, but no significant news items were extracted.")
        return []

    print(f"✅ Scraped {len(unique_news_text)} unique news/blog items.")
    print("Preview of first 5 items:")
    for idx, item in enumerate(unique_news_text[:5]):
        print(f"{idx + 1}. {item[:100]}...")

    # RETURN A LIST OF SNIPPETS
    return unique_news_text


def analyze_sentiment(news_snippets, target_material):
    """
    Filters the scraped news snippets for the target material and runs VADER analysis on the relevant text.
    """
    if not news_snippets:
        print("Cannot analyze sentiment: Input news list is empty.")
        return

    print(f"\n2. 🧠 Analyzing sentiment for specific material: {target_material.upper()}...")

    target_material_lower = target_material.lower()

    # ----------------------------------------------------
    # FIX: Filter Step - Only select news mentioning the target material
    # ----------------------------------------------------
    relevant_snippets = [
        snippet for snippet in news_snippets
        if target_material_lower in snippet.lower()
    ]

    if not relevant_snippets:
        print(f"⚠️ Warning: Found no news snippets mentioning '{target_material}'.")
        print("The sentiment below is based on the general overall market news.")
        # If no specific news, analyze the entire document to gauge general market mood
        analysis_text = " ".join(news_snippets)
    else:
        print(f"   -> Found {len(relevant_snippets)} relevant snippet(s) for {target_material.upper()}.")
        # Merge the relevant snippets for a focused analysis
        analysis_text = " ".join(relevant_snippets)

    # Get the raw VADER scores (neg, neu, pos, compound)
    scores = sid.polarity_scores(analysis_text)
    compound_score = scores['compound']

    # VADER Classification (standard thresholds)
    if compound_score >= 0.05:
        impact = "GOOD (Bullish/Price UP) 📈"
    elif compound_score <= -0.05:
        impact = "BAD (Bearish/Price DOWN) 📉"
    else:
        impact = "NEUTRAL ↔️"

    print("\n=======================================================")
    print(f"  MARKET SENTIMENT IMPACT REPORT on {target_material.upper()}")
    print("=======================================================")
    print(f"  VADER Compound Score: {compound_score:.3f}")
    print(f"  Predicted Price Effect: {impact}")
    print("-------------------------------------------------------")
    print(f"  Raw Scores:")
    print(f"    Positive (pos): {scores['pos']:.3f}")
    print(f"    Negative (neg): {scores['neg']:.3f}")
    print(f"    Neutral (neu): {scores['neu']:.3f}")
    print("=======================================================")


def main_scraper_analysis():
    """Wraps scraping and sentiment analysis together."""
    # Check for necessary libraries before proceeding
    try:
        import requests, bs4, nltk
    except ImportError as e:
        print(f"❌ CRITICAL ERROR: Missing required Python library: {e.name}")
        print("Please install them using: pip install requests beautifulsoup4 nltk")
        return

    target_material = input("\nEnter raw material for sentiment analysis (e.g., Copper, Steel): ").strip()
    if not target_material:
        print("Material name cannot be empty. Exiting.")
        return

    # Call the scraper, which now returns a LIST of text snippets
    scraped_snippets = scrape_metalbook_news()

    if scraped_snippets:
        # Pass the list of snippets to the analyzer function
        analyze_sentiment(scraped_snippets, target_material)
    else:
        print("No significant news extracted from the site to analyze.")


if __name__ == '__main__':
    main_scraper_analysis()