import pandas as pd

df = pd.read_csv(
    "DataCoSupplyChainDataset.csv",
    encoding="latin1",
    low_memory=False
)

selected_columns = [
    "Late_delivery_risk",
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

df = df[selected_columns]

# sınıf dağılımını koruyarak örnekleme
df_clean = (
    df.groupby("Late_delivery_risk", group_keys=False)
      .apply(
          lambda x: x.sample(
              min(10000, len(x)),
              random_state=42
          )
      )
)

df_clean.to_csv(
    "DataCoSupplyChain_clean.csv",
    index=False
)

print(df_clean.shape)