"""Shared, Streamlit-independent code used by app.py and tune_model.py."""
import json
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "data/DataCoSupplyChain_clean.csv"
BEST_PARAMS_PATH = "data/best_params.json"
CV_RESULTS_PATH = "data/cv_results.csv"

TARGET = "Late_delivery_risk"
RANDOM_STATE = 42
TEST_SIZE = 0.20

CATEGORICAL_FEATURES = [
    "Type",
    "Category Name",
    "Department Name",
    "Customer Segment",
    "Market",
    "Order Region",
    "Order Country",
    "Shipping Mode",
]

DATE_FEATURES = [
    "Order Year",
    "Order Month",
    "Order Day",
    "Order Weekday",
    "Order Hour",
]

NUMERIC_FEATURES = [
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Quantity",
    "Product Price",
    "Sales",
] + DATE_FEATURES

SELECTED_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Used when data/best_params.json (written by tune_model.py) does not exist.
DEFAULT_PARAMS = {
    "n_estimators": 150,
    "max_depth": 16,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
}


def load_data(path=DATA_PATH):
    data = pd.read_csv(path, encoding="utf-8")
    data.columns = data.columns.str.strip()

    required = [TARGET] + SELECTED_FEATURES
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError("Missing required columns in dataset: " + ", ".join(missing))

    data = data[required].copy()
    for col in [TARGET] + NUMERIC_FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=[TARGET]).copy()
    data[TARGET] = data[TARGET].astype(int)
    return data.drop_duplicates().reset_index(drop=True)


def split_data(data):
    X = data[SELECTED_FEATURES].copy()
    y = data[TARGET].copy()
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def build_preprocessor(numeric=None, categorical=None):
    """Imputation + one-hot encoding. Fitted on the training set only (inside a Pipeline)."""
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    transformers = []
    if numeric:
        transformers.append(
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric)
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers=transformers)


def build_pipeline(params=None, numeric=None, categorical=None):
    params = dict(DEFAULT_PARAMS if params is None else params)
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(numeric, categorical)),
            (
                "classifier",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced",
                    **params,
                ),
            ),
        ]
    )


def load_best_params():
    """Returns (params, info). `info` is None when no tuning file exists."""
    if os.path.exists(BEST_PARAMS_PATH):
        with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as f:
            info = json.load(f)
        return info["best_params"], info
    return dict(DEFAULT_PARAMS), None
