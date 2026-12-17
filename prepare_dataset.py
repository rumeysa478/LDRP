"""
Builds data/DataCoSupplyChain_clean.csv from the raw DataCo dataset.

Raw data : https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis
Run once : python prepare_dataset.py
"""
import unicodedata

import pandas as pd

RAW_PATH = "data/DataCoSupplyChainDataset.csv"
OUT_PATH = "data/DataCoSupplyChain_clean.csv"
SAMPLE_SIZE = 60000
RANDOM_STATE = 42

TARGET = "Late_delivery_risk"

# Only information that is known when the order is placed.
# Deliberately EXCLUDED (leakage / outcome-time information):
#   - "Days for shipping (real)", "Delivery Status", "shipping date (DateOrders)"
#     -> they directly contain / are derived from the delivery outcome.
#   - "Order Status" -> CANCELED and SUSPECTED_FRAUD orders are always "not late"
#     (0% late rate), so the column leaks outcome-time information.
CATEGORICAL = [
    "Type",
    "Category Name",
    "Department Name",
    "Customer Segment",
    "Market",
    "Order Region",
    "Order Country",
    "Shipping Mode",
]
NUMERIC = [
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Quantity",
    "Product Price",
    "Sales",
]
DATE_COLUMN = "order date (DateOrders)"

COUNTRY_EN = {
    "afganistan": "Afghanistan", "albania": "Albania", "alemania": "Germany",
    "angola": "Angola", "arabia saudi": "Saudi Arabia", "argelia": "Algeria",
    "argentina": "Argentina", "armenia": "Armenia", "australia": "Australia",
    "austria": "Austria", "azerbaiyan": "Azerbaijan", "banglades": "Bangladesh",
    "barbados": "Barbados", "barein": "Bahrain", "belice": "Belize", "benin": "Benin",
    "bielorrusia": "Belarus", "bolivia": "Bolivia",
    "bosnia y herzegovina": "Bosnia and Herzegovina", "botsuana": "Botswana",
    "brasil": "Brazil", "bulgaria": "Bulgaria", "burkina faso": "Burkina Faso",
    "burundi": "Burundi", "butan": "Bhutan", "belgica": "Belgium", "camboya": "Cambodia",
    "camerun": "Cameroon", "canada": "Canada", "chad": "Chad", "chile": "Chile",
    "china": "China", "chipre": "Cyprus", "colombia": "Colombia",
    "corea del sur": "South Korea", "costa rica": "Costa Rica",
    "costa de marfil": "Ivory Coast", "croacia": "Croatia", "cuba": "Cuba",
    "dinamarca": "Denmark", "ecuador": "Ecuador", "egipto": "Egypt",
    "el salvador": "El Salvador", "emiratos arabes unidos": "United Arab Emirates",
    "eritrea": "Eritrea", "eslovaquia": "Slovakia", "eslovenia": "Slovenia",
    "espana": "Spain", "estados unidos": "United States", "estonia": "Estonia",
    "etiopia": "Ethiopia", "filipinas": "Philippines", "finlandia": "Finland",
    "francia": "France", "gabon": "Gabon", "georgia": "Georgia", "ghana": "Ghana",
    "grecia": "Greece", "guadalupe": "Guadeloupe", "guatemala": "Guatemala",
    "guayana francesa": "French Guiana", "guinea": "Guinea",
    "guinea ecuatorial": "Equatorial Guinea", "guinea-bissau": "Guinea-Bissau",
    "guyana": "Guyana", "haiti": "Haiti", "honduras": "Honduras", "hong kong": "Hong Kong",
    "hungria": "Hungary", "india": "India", "indonesia": "Indonesia", "irak": "Iraq",
    "irlanda": "Ireland", "iran": "Iran", "israel": "Israel", "italia": "Italy",
    "jamaica": "Jamaica", "japon": "Japan", "jordania": "Jordan",
    "kazajistan": "Kazakhstan", "kenia": "Kenya", "kirguistan": "Kyrgyzstan",
    "kuwait": "Kuwait", "laos": "Laos", "lesoto": "Lesotho", "liberia": "Liberia",
    "libia": "Libya", "lituania": "Lithuania", "luxemburgo": "Luxembourg",
    "libano": "Lebanon", "macedonia": "North Macedonia", "madagascar": "Madagascar",
    "malasia": "Malaysia", "mali": "Mali", "marruecos": "Morocco",
    "martinica": "Martinique", "mauritania": "Mauritania", "moldavia": "Moldova",
    "mongolia": "Mongolia", "montenegro": "Montenegro", "mozambique": "Mozambique",
    "myanmar (birmania)": "Myanmar", "mexico": "Mexico", "namibia": "Namibia",
    "nepal": "Nepal", "nicaragua": "Nicaragua", "nigeria": "Nigeria",
    "noruega": "Norway", "nueva zelanda": "New Zealand", "niger": "Niger", "oman": "Oman",
    "pakistan": "Pakistan", "panama": "Panama", "papua nueva guinea": "Papua New Guinea",
    "paraguay": "Paraguay", "paises bajos": "Netherlands", "peru": "Peru",
    "polonia": "Poland", "portugal": "Portugal", "qatar": "Qatar",
    "reino unido": "United Kingdom", "republica centroafricana": "Central African Republic",
    "republica checa": "Czech Republic",
    "republica democratica del congo": "Democratic Republic of the Congo",
    "republica dominicana": "Dominican Republic", "republica de gambia": "Gambia",
    "republica del congo": "Republic of the Congo", "ruanda": "Rwanda",
    "rumania": "Romania", "rusia": "Russia", "senegal": "Senegal", "serbia": "Serbia",
    "sierra leona": "Sierra Leone", "singapur": "Singapore", "siria": "Syria",
    "somalia": "Somalia", "sri lanka": "Sri Lanka", "suazilandia": "Eswatini",
    "sudafrica": "South Africa", "sudan": "Sudan", "sudan del sur": "South Sudan",
    "suecia": "Sweden", "suiza": "Switzerland", "surinam": "Suriname",
    "sahara occidental": "Western Sahara", "tailandia": "Thailand", "taiwan": "Taiwan",
    "tanzania": "Tanzania", "tayikistan": "Tajikistan", "togo": "Togo",
    "trinidad y tobago": "Trinidad and Tobago", "turkmenistan": "Turkmenistan",
    "turquia": "Turkey", "tunez": "Tunisia", "ucrania": "Ukraine", "uganda": "Uganda",
    "uruguay": "Uruguay", "uzbekistan": "Uzbekistan", "venezuela": "Venezuela",
    "vietnam": "Vietnam", "yemen": "Yemen", "yibuti": "Djibouti", "zambia": "Zambia",
    "zimbabue": "Zimbabwe",
}

MARKET_EN = {
    "LATAM": "Latin America",
    "USCA": "United States and Canada",
}

REGION_EN = {
    "South of USA": "Southern United States",
    "West of USA": "Western United States",
    "East of USA": "Eastern United States",
    "US Center": "Central United States",
}


def _key(value):
    """Lower-case, accent-free lookup key."""
    value = unicodedata.normalize("NFKD", str(value).strip())
    return "".join(ch for ch in value if not unicodedata.combining(ch)).lower()


def translate_country(value):
    return COUNTRY_EN.get(_key(value), str(value).strip())


def main():
    # The raw Kaggle file is encoded as latin-1 (Spanish country names).
    df = pd.read_csv(RAW_PATH, encoding="latin1", low_memory=False)
    df.columns = df.columns.str.strip()

    # --- date features: the order date is known when the order is placed ----
    order_date = pd.to_datetime(df[DATE_COLUMN])
    df["Order Year"] = order_date.dt.year
    df["Order Month"] = order_date.dt.month
    df["Order Day"] = order_date.dt.day
    df["Order Weekday"] = order_date.dt.dayofweek      # Monday = 0
    df["Order Hour"] = order_date.dt.hour
    date_features = ["Order Year", "Order Month", "Order Day", "Order Weekday", "Order Hour"]

    # --- text clean-up (done once here, so the app can read plain UTF-8) ----
    df["Order Country"] = df["Order Country"].apply(translate_country)
    df["Market"] = df["Market"].str.strip().replace(MARKET_EN)
    df["Order Region"] = (
        df["Order Region"].str.strip().str.replace(r"\s+", " ", regex=True).replace(REGION_EN)
    )
    for col in ["Type", "Category Name", "Department Name", "Customer Segment", "Shipping Mode"]:
        df[col] = df[col].astype(str).str.strip()

    columns = [TARGET] + CATEGORICAL + NUMERIC + date_features
    df = df[columns].drop_duplicates().reset_index(drop=True)

    sample_df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)

    # Sanity check: every country name should now be plain ASCII English.
    leftover = [c for c in sample_df["Order Country"].unique() if not c.isascii()]
    print("Countries with non-English characters (should be empty):", leftover)
    print(sample_df.shape)
    print(sample_df[TARGET].value_counts(normalize=True).round(3).to_dict())
    sample_df.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
