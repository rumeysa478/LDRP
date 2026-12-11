import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Late Delivery Risk Prediction",
    layout="wide"
)

st.title("Late Delivery Risk Prediction in Supply Chains")

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/DataCoSupplyChainDataset.csv",
        encoding="latin1",
        low_memory=False
    )

    remove_cols = [
        "Delivery Status",
        "Days for shipping (real)",
        "Customer Id",
        "Order Customer Id",
        "Order Id",
        "Order Item Id",
        "Customer Fname",
        "Customer Lname",
        "Customer Street",
        "Customer Email",
        "Customer Password",
        "Product Description",
        "Product Status",
        "Product Image"
    ]

    existing_cols = [c for c in remove_cols if c in df.columns]

    df = df.drop(columns=existing_cols)

    return df

df = load_data()

# ---------------------------------------------------
# TARGET & FEATURES
# ---------------------------------------------------

target = "Late_delivery_risk"

selected_features = [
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

X = df[selected_features]
y = df[target]

numeric_features = [
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Quantity",
    "Product Price",
    "Sales"
]

categorical_features = [
    "Type",
    "Category Name",
    "Customer Segment",
    "Customer State",
    "Department Name",
    "Market",
    "Order Region",
    "Order Country",
    "Shipping Mode",
    "Order Status"
]

# ---------------------------------------------------
# TRAIN TEST
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            SimpleImputer(strategy="median"),
            numeric_features
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42
            )
        )
    ]
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy

# ---------------------------------------------------
# TABS
# ---------------------------------------------------

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Data Overview",
    "Visualization",
    "Preprocessing",
    "Feature Importance",
    "Classification Model",
    "Prediction"
])

# ===================================================
# TAB 1
# ===================================================

with tab1:

    st.header("Dataset Overview")

    st.write(
        """
        This project predicts whether an order is at risk of
        late delivery using supply chain and customer data.
        """
    )

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Shape")
    st.write(df.shape)

    st.subheader("Data Types")
    st.write(df.dtypes)

    st.subheader("Summary Statistics")
    st.write(df.describe())

    st.subheader("Target Class Distribution")

    fig, ax = plt.subplots()

    sns.countplot(
        x=target,
        data=df,
        ax=ax
    )

    st.pyplot(fig)

# ===================================================
# TAB 2
# ===================================================

with tab2:

    st.header("Data Visualization")

    st.subheader("Scatter Plot")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.scatterplot(
        data=df,
        x="Sales",
        y="Benefit per order",
        hue="Late_delivery_risk",
        alpha=.4,
        ax=ax
    )

    st.pyplot(fig)

    st.info(
        "This chart compares sales and benefit values. "
        "Color indicates late delivery risk. "
        "We can observe whether profitable or high-value "
        "orders are associated with delivery delays."
    )

    st.subheader("Histogram")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.histplot(
        df["Sales"],
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

    st.info(
        "The histogram shows the distribution of sales values. "
        "The dataset contains many small and medium-sized orders "
        "and fewer very large orders."
    )

    st.subheader("Box Plot")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.boxplot(
        x="Late_delivery_risk",
        y="Days for shipment (scheduled)",
        data=df,
        ax=ax
    )

    st.pyplot(fig)

    st.info(
        "This box plot compares scheduled shipping times across classes. "
        "Differences between groups may indicate a relationship "
        "between scheduled shipment duration and delay risk."
    )

# ===================================================
# TAB 3
# ===================================================

with tab3:

    st.header("Data Preprocessing")

    st.subheader("Missing Values")

    missing_df = pd.DataFrame(
        df.isnull().sum(),
        columns=["Missing Values"]
    )

    st.dataframe(
        missing_df.sort_values(
            "Missing Values",
            ascending=False
        )
    )

    st.markdown(
        """
        Missing values are handled using:

        - Median imputation for numeric variables
        - Most frequent value imputation for categorical variables
        """
    )

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(
        include=np.number
    )

    corr = numeric_df.corr()

    fig, ax = plt.subplots(
        figsize=(10,8)
    )

    sns.heatmap(
        corr,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    st.markdown(
        """
        Correlation analysis helps identify highly related variables.
        Very strong correlations may indicate redundant information.

        Scale check:
        Random Forest is not sensitive to feature scale,
        therefore normalization was not applied.
        """
    )

# ===================================================
# TAB 4
# ===================================================

with tab4:

    st.header("Feature Importance")

    rf = model.named_steps["classifier"]

    transformed_columns = (
        numeric_features +
        list(
            model.named_steps["preprocessor"]
            .named_transformers_["cat"]
            .named_steps["encoder"]
            .get_feature_names_out(categorical_features)
        )
    )

    importances = rf.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": transformed_columns,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    st.dataframe(
        importance_df.head(20)
    )

    fig, ax = plt.subplots(
        figsize=(10,6)
    )

    sns.barplot(
        data=importance_df.head(15),
        y="Feature",
        x="Importance",
        ax=ax
    )

    st.pyplot(fig)

    st.markdown(
        """
        The variables with the highest importance contribute the most
        to late delivery prediction. These features help explain
        why some orders are more likely to be delayed.
        """
    )

# ===================================================
# TAB 5
# ===================================================

with tab5:

    st.header("Classification Model")

    st.write(
        "Algorithm: Random Forest Classifier"
    )

    st.metric(
        "Accuracy",
        f"{accuracy:.4f}"
    )

    st.metric(
        "Error Rate",
        f"{error_rate:.4f}"
    )

    st.markdown(
        """
        Random Forest was selected because it performs well on
        mixed categorical and numerical datasets and does not
        require feature scaling.
        """
    )

# ===================================================
# TAB 6
# ===================================================

with tab6:

    st.header("Make a Prediction")

    user_data = {}

    for col in categorical_features:

        user_data[col] = st.selectbox(
            col,
            sorted(df[col].dropna().unique())
        )

    for col in numeric_features:

        user_data[col] = st.number_input(
            col,
            value=float(df[col].median())
        )

    if st.button("Predict"):

        input_df = pd.DataFrame([user_data])

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        if prediction == 1:
            st.error(
                "High Risk of Late Delivery"
            )
        else:
            st.success(
                "Low Risk of Late Delivery"
            )

        st.write(
            f"Probability (No Delay): {probabilities[0]:.2%}"
        )

        st.write(
            f"Probability (Late Delivery): {probabilities[1]:.2%}"
        )

        st.metric(
            "Model Accuracy",
            f"{accuracy:.4f}"
        )

        st.metric(
            "Model Error Rate",
            f"{error_rate:.4f}"
        )
