import pandas as pd

df = pd.read_csv(
    "data/DataCoSupplyChainDataset.csv",
    encoding="latin1",
    low_memory=False
)

features = [
    "Type",
    "Category Name",
    "Customer Segment",
    "Customer State",
    "Department Name",
    "Market",
    "Order Region",
    "Order Country",
    "Shipping Mode",
    "Order Status",
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Quantity",
    "Product Price",
    "Sales"
]

target = "Late_delivery_risk"

sample_df = df.sample(
    n=20000,
    random_state=42
)

sample_df = sample_df[[target] + features]

print(sample_df.columns.tolist())
print(sample_df.shape)

sample_df.to_csv(
    "data/DataCoSupplyChain_clean.csv",
    index=False
)