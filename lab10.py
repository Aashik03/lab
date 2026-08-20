# Web Mining for Data Extraction and Database Creation
import requests
import pandas as pd
import sqlite3
import re
from bs4 import BeautifulSoup
from collections import Counter

# Load website
url = "https://quotes.toscrape.com/"
response = requests.get(url)

print("Status Code:", response.status_code)

soup = BeautifulSoup(response.text, "html.parser")

# Extract data
data = []

for quote in soup.find_all("div", class_="quote"):
    text = quote.find("span", class_="text").get_text(strip=True)
    author = quote.find("small", class_="author").get_text(strip=True)

    tags = [
        tag.get_text(strip=True)
        for tag in quote.find_all("a", class_="tag")
    ]

    data.append({
        "Quote": text,
        "Author": author,
        "Tags": ", ".join(tags)
    })

# Create DataFrame
df = pd.DataFrame(data)

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["Cleaned_Quote"] = df["Quote"].apply(clean_text)

# ---------------- DATABASE CREATION ----------------

conn = sqlite3.connect("quotes_database.db")

df.to_sql(
    "quotes",
    conn,
    if_exists="replace",
    index=False
)

print("\nDatabase 'quotes_database.db' created successfully!")

# Read data from database
result = pd.read_sql(
    "SELECT * FROM quotes",
    conn
)

print("\nData Stored in Database:")
print(result.head())

# ---------------- BASIC ANALYSIS ----------------

# Word frequency
words = " ".join(result["Cleaned_Quote"]).split()
word_count = Counter(words)

print("\nTop 10 Most Frequent Words:")
print(word_count.most_common(10))

# Author frequency
print("\nAuthor Frequency:")
print(result["Author"].value_counts())

# Total quotes
print("\nTotal Quotes:", len(result))

# Most common author
print(
    "\nMost Frequent Author:",
    result["Author"].value_counts().idxmax()
)

# Average number of tags
tag_count = result["Tags"].apply(
    lambda x: len(x.split(",")) if x else 0
)

print(
    "Average Tags per Quote:",
    round(tag_count.mean(), 2)
)

conn.close()

print("\nAnalysis completed successfully!")