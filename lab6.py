# Association Rule Mining using Apriori
import pandas as pd
import matplotlib.pyplot as plt

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Load dataset
data = pd.read_csv("Groceries_dataset.csv")

# Create transactions
transactions = data.groupby(
    ["Member_number", "Date"]
)["itemDescription"].apply(list).tolist()

print("Number of Transactions:", len(transactions))

# One-hot encoding
te = TransactionEncoder()
te_data = te.fit(transactions).transform(transactions)

df = pd.DataFrame(
    te_data,
    columns=te.columns_
)

# Frequent itemsets
frequent_itemsets = apriori(
    df,
    min_support=0.001,
    use_colnames=True
)

print("\nFrequent Itemsets:")
print(frequent_itemsets)

# Association rules
rules = association_rules(
    frequent_itemsets,
    metric="lift",
    min_threshold=1
)

print("\nAssociation Rules:")
print(
    rules[
        ["antecedents", "consequents",
         "support", "confidence", "lift"]
    ]
)

# Top 10 rules by lift
top_rules = rules.sort_values(
    by="lift",
    ascending=False
).head(10)

print("\nTop 10 Rules by Lift:")
print(
    top_rules[
        ["antecedents", "consequents",
         "support", "confidence", "lift"]
    ]
)

# Plot top 10 rules
plt.figure(figsize=(8, 5))

plt.bar(
    range(len(top_rules)),
    top_rules["lift"]
)

plt.xlabel("Association Rules")
plt.ylabel("Lift")
plt.title("Top 10 Association Rules by Lift")
plt.xticks(range(len(top_rules)), range(1, len(top_rules) + 1))

plt.tight_layout()
plt.show()