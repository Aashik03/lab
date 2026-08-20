import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori

# Load dataset
data = pd.read_csv("Groceries_dataset.csv")

# Group transactions
transactions = data.groupby(
    ['Member_number', 'Date']
)['itemDescription'].apply(list).tolist()

# One-hot encoding
te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_array, columns=te.columns_)

# Generate frequent itemsets
frequent_itemsets = apriori(
    df,
    min_support=0.001,
    use_colnames=True
)

print("Frequent Itemsets:")
print(frequent_itemsets)

# Find infrequent itemsets (support < 0.005)
infrequent_itemsets = frequent_itemsets[
    frequent_itemsets["support"] < 0.005
]

print("\nInfrequent Itemsets:")
print(infrequent_itemsets)