# Web mining for text data extraction and analysis
import requests
import pandas as pd
from bs4 import BeautifulSoup

url = "https://quotes.toscrape.com/"
response = requests.get(url)

print("Status Code:", response.status_code)

soup = BeautifulSoup(response.text, "html.parser")

data = []

for quote in soup.find_all("div", class_="quote"):
    text = quote.find("span", class_="text").get_text(strip=True)
    author = quote.find("small", class_="author").get_text(strip=True)
    tags = [tag.get_text(strip=True) for tag in quote.find_all("a", class_="tag")]

    data.append({
        "Quote": text,
        "Author": author,
        "Tags": ", ".join(tags)
    })

df = pd.DataFrame(data)

print("\nCollected Data:")
print(df)

print("\nNumber of Quotes:", len(df))

# Save dataset
df.to_csv("quotes_data.csv", index=False)

print("\nData saved as quotes_data.csv")