import requests
from bs4 import BeautifulSoup


def scrape_mmr_news():
    url = "https://mmronline.com/Home.aspx"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    response = requests.get(url, headers=headers)
    if response.status_code != 200:
        print("Failed to fetch page:", response.status_code)
        return

    soup = BeautifulSoup(response.text, "html.parser")

    # Get Top News headlines
    print("TOP NEWS:")
    for item in soup.find_all('div', class_='home_topnews'):
        for headline in item.find_all(['h2', 'h3', 'a']):
            print(headline.get_text(strip=True))

    # News body sections
    print("\nMAIN RAW MATERIAL/METALS NEWS:")
    for meta_section in soup.find_all('div', class_='home_news_body'):
        for headline in meta_section.find_all(['h2', 'h3', 'a']):
            print(headline.get_text(strip=True))

    # Get Price Updates (string search example)
    page_text = soup.get_text()
    price_section = []
    for line in page_text.split("\n"):
        if "Price Updates:" in line or "Domestic Prices:" in line or "FORGING RATES" in line:
            price_section.append(line.strip())
        if line.strip().startswith(("Cotton")):
            price_section.append(line.strip())
    if price_section:
        print("\nPRICE UPDATES:")
        for line in price_section:
            print(line)


if __name__ == '__main__':
    scrape_mmr_news()
