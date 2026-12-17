import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import unicodedata

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ===================================================
# PAGE CONFIGURATION
# ===================================================

st.set_page_config(
    page_title="Late Delivery Risk Prediction",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Late Delivery Risk Prediction in Supply Chains")
st.caption(
    "An interactive classification application for predicting "
    "late-delivery risk in supply-chain orders."
)


# ===================================================
# CONSTANTS & DATASET METADATA
# ===================================================

DATASET_NAME = "DataCo Smart Supply Chain for Big Data Analysis (Cleaned 20k Sample)"
DATASET_SOURCE_URL = "https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis"

TARGET = "Late_delivery_risk"

NUMERIC_FEATURES = [
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Quantity",
    "Product Price",
    "Sales"
]

CATEGORICAL_FEATURES = [
    "Type",
    "Category Name",
    "Customer Segment",
    "Market",
    "Order Region",
    "Order Country",
    "Shipping Mode",
    "Order Status"
]

SELECTED_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


# ===================================================
# HELPER FUNCTIONS
# ===================================================

def repair_text(value):
    """Repairs common Mojibake / encoding issues such as MÃ©xico -> México."""
    if not isinstance(value, str):
        return value

    value = value.strip()

    try:
        if any(symbol in value for symbol in ["Ã", "Â", ""]):
            value = value.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    return value.strip()


def normalize_country_key(value):
    """Normalizes country names for lookup matching."""
    value = repair_text(value)
    if not isinstance(value, str):
        return value

    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return value.strip().lower()


COUNTRY_TRANSLATIONS = {
    "alemania": "Germany",
    "arabia saudita": "Saudi Arabia",
    "argelia": "Algeria",
    "austria": "Austria",
    "australia": "Australia",
    "belgica": "Belgium",
    "brasil": "Brazil",
    "canada": "Canada",
    "chile": "Chile",
    "china": "China",
    "colombia": "Colombia",
    "corea del sur": "South Korea",
    "costa rica": "Costa Rica",
    "cuba": "Cuba",
    "dinamarca": "Denmark",
    "ecuador": "Ecuador",
    "egipto": "Egypt",
    "el salvador": "El Salvador",
    "emiratos arabes unidos": "United Arab Emirates",
    "eslovaquia": "Slovakia",
    "eslovenia": "Slovenia",
    "espana": "Spain",
    "estados unidos": "United States",
    "ee. uu.": "United States",
    "finlandia": "Finland",
    "francia": "France",
    "grecia": "Greece",
    "guatemala": "Guatemala",
    "haiti": "Haiti",
    "holanda": "Netherlands",
    "honduras": "Honduras",
    "hong kong": "Hong Kong",
    "hungria": "Hungary",
    "india": "India",
    "indonesia": "Indonesia",
    "irak": "Iraq",
    "irlanda": "Ireland",
    "israel": "Israel",
    "italia": "Italy",
    "japon": "Japan",
    "jordania": "Jordan",
    "kenia": "Kenya",
    "libano": "Lebanon",
    "malasia": "Malaysia",
    "marruecos": "Morocco",
    "mexico": "Mexico",
    "nicaragua": "Nicaragua",
    "nigeria": "Nigeria",
    "noruega": "Norway",
    "nueva zelanda": "New Zealand",
    "pakistan": "Pakistan",
    "panama": "Panama",
    "paraguay": "Paraguay",
    "peru": "Peru",
    "polonia": "Poland",
    "portugal": "Portugal",
    "puerto rico": "Puerto Rico",
    "reino unido": "United Kingdom",
    "republica checa": "Czech Republic",
    "republica dominicana": "Dominican Republic",
    "rumania": "Romania",
    "rusia": "Russia",
    "senegal": "Senegal",
    "singapur": "Singapore",
    "sudafrica": "South Africa",
    "sudan": "Sudan",
    "suecia": "Sweden",
    "suiza": "Switzerland",
    "tailandia": "Thailand",
    "tanzania": "Tanzania",
    "turquia": "Turkey",
    "ucrania": "Ukraine",
    "uruguay": "Uruguay",
    "venezuela": "Venezuela",
    "vietnam": "Vietnam"
}


def translate_country(value):
    repaired_value = repair_text(value)
    normalized_key = normalize_country_key(repaired_value)
    return COUNTRY_TRANSLATIONS.get(normalized_key, repaired_value)


# ===================================================
# LOAD AND CLEAN DATA
# ===================================================

@st.cache_data(show_spinner=False)
def load_data():
    data = pd.read_csv(
        "data/DataCoSupplyChain_clean.csv",
        encoding="latin1",
        low_memory=False
    )

    data.columns = data.columns.str.strip()

    required_columns = [TARGET] + SELECTED_FEATURES
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(
            "Missing required columns in dataset: " + ", ".join(missing_columns)
        )

    data = data[required_columns].copy()

    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].apply(repair_text)

    market_names = {
        "LATAM": "Latin America",
        "USCA": "United States and Canada",
        "Pacific Asia": "Pacific Asia",
        "Europe": "Europe",
        "Africa": "Africa"
    }
    data["Market"] = data["Market"].replace(market_names)

    data["Order Region"] = (
        data["Order Region"]
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .replace({
            "South of USA": "Southern United States",
            "West of USA": "Western United States",
            "East of USA": "Eastern United States",
            "US Center": "Central United States"
        })
    )

    data["Order Country"] = data["Order Country"].apply(translate_country)

    for col in [TARGET] + NUMERIC_FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=[TARGET]).copy()
    data[TARGET] = data[TARGET].astype(int)
    data = data.drop_duplicates().reset_index(drop=True)

    return data


try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset file not found at 'data/DataCoSupplyChain_clean.csv'.")
    st.stop()
except pd.errors.EmptyDataError:
    st.error("Dataset file 'data/DataCoSupplyChain_clean.csv' is empty.")
    st.stop()
except ValueError as error:
    st.error(str(error))
    st.stop()


# ===================================================
# TRAIN / TEST SPLIT & LEAKAGE-FREE PIPELINE
# ===================================================

X = df[SELECTED_FEATURES].copy()
y = df[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                min_frequency=50,
                handle_unknown="ignore",
                sparse_output=True
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ]
)


@st.cache_resource(show_spinner="Training the classification model...")
def train_model(training_features, training_target, test_features, test_target):
    classification_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=None,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                    class_weight=None
                )
            )
        ]
    )

    classification_pipeline.fit(training_features, training_target)
    test_predictions = classification_pipeline.predict(test_features)
    model_accuracy = accuracy_score(test_target, test_predictions)
    model_error_rate = 1.0 - model_accuracy

    return classification_pipeline, test_predictions, model_accuracy, model_error_rate

model, y_pred, accuracy, error_rate = train_model(X_train, y_train, X_test, y_test)


# ===================================================
# TABS
# ===================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data Overview",
    "2. Visualization",
    "3. Preprocessing",
    "4. Feature Importance",
    "5. Classification Model",
    "6. Prediction"
])


# ===================================================
# TAB 1 - DATA OVERVIEW
# ===================================================

with tab1:
    st.header("Dataset Overview & Problem Context")

    st.markdown(
        f"""
        * **Dataset:** {DATASET_NAME}
        * **Source:** [{DATASET_SOURCE_URL}]({DATASET_SOURCE_URL})
        * **What each row represents:** A supply-chain order line item with shipping mode, scheduled delivery days, order financials, and customer/region attributes.
        * **Why it matters today:** Late deliveries increase logistics costs, erode customer trust, and disrupt inventory planning in e-commerce and global supply chains. Logistics managers and operations teams can use early risk predictions to prioritize high-risk shipments or adjust shipping modes proactively.
        * **Target variable:** `Late_delivery_risk` (`0` = No late-delivery risk, `1` = Late-delivery risk).
        """
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", f"{df.shape[0]:,}")
    m2.metric("Columns", f"{df.shape[1]}")
    m3.metric("Predictive Variables", f"{len(SELECTED_FEATURES)}")

    st.subheader("Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Target & Predictive Variables")
        st.markdown(
            f"""
            * **Target:** `{TARGET}`
            * **Categorical predictors ({len(CATEGORICAL_FEATURES)}):** `{", ".join(CATEGORICAL_FEATURES)}`
            * **Numeric predictors ({len(NUMERIC_FEATURES)}):** `{", ".join(NUMERIC_FEATURES)}`
            """
        )
    with c2:
        st.subheader("Data Types")
        dtypes_df = (
            df.dtypes.astype(str)
            .rename("Data Type")
            .reset_index()
            .rename(columns={"index": "Column"})
        )
        st.dataframe(dtypes_df, hide_index=True, use_container_width=True)

    st.subheader("Summary Statistics (Numeric Variables)")
    st.dataframe(df[NUMERIC_FEATURES + [TARGET]].describe().T, use_container_width=True)

    st.subheader("Target Class Distribution")
    target_counts = df[TARGET].value_counts().sort_index()
    plot_target = df.copy()
    plot_target["Delivery Risk"] = plot_target[TARGET].map({
        0: "No Late-Delivery Risk (0)",
        1: "Late-Delivery Risk (1)"
    })

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(
        data=plot_target,
        x="Delivery Risk",
        hue="Delivery Risk",
        palette=["#2E8B57", "#D9534F"],
        legend=False,
        ax=ax
    )
    ax.set_title("Target Class Distribution")
    ax.set_xlabel("Delivery Risk Class")
    ax.set_ylabel("Order Count")
    st.pyplot(fig)
    plt.close(fig)

    p0 = target_counts.get(0, 0) / len(df)
    p1 = target_counts.get(1, 0) / len(df)
    st.info(
        f"Class 0 (No Risk) accounts for {p0:.1%} ({target_counts.get(0, 0):,} rows) and "
        f"Class 1 (Late Risk) accounts for {p1:.1%} ({target_counts.get(1, 0):,} rows). "
        "Stratified train-test splitting preserves this ratio."
    )


# ===================================================
# TAB 2 - VISUALIZATION
# ===================================================

with tab2:
    st.header("Data Visualization")

    visual_df = df.copy()
    visual_df["Delivery Risk"] = visual_df[TARGET].map({
        0: "No Late-Delivery Risk",
        1: "Late-Delivery Risk"
    })

    st.subheader("1. Scatter Plot")
    scatter_sample = visual_df.sample(n=min(5000, len(visual_df)), random_state=42)
    sc_col1, sc_col2 = st.columns([2, 1])

    with sc_col1:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.scatterplot(
            data=scatter_sample,
            x="Sales",
            y="Benefit per order",
            hue="Delivery Risk",
            alpha=0.45,
            palette={"No Late-Delivery Risk": "#2E8B57", "Late-Delivery Risk": "#D9534F"},
            ax=ax
        )
        ax.set_title("Sales vs. Benefit per Order by Delivery Risk")
        ax.set_xlabel("Sales")
        ax.set_ylabel("Benefit per Order")
        st.pyplot(fig)
        plt.close(fig)

    with sc_col2:
        st.info(
            "**What it shows:** The relationship between order sales and benefit per order, "
            "colored by late-delivery risk.\n\n"
            "**Observation:** Both classes overlap heavily across the entire value range, "
            "with several negative-profit outliers (loss-making orders) appearing in both groups.\n\n"
            "**Meaning for classification:** Financial amounts alone cannot cleanly separate "
            "late-risk orders from on-time orders, so shipping and regional attributes are "
            "essential for accurate prediction."
        )

    st.subheader("2. Histogram")
    h_col1, h_col2 = st.columns([2, 1])

    with h_col1:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.histplot(
            data=visual_df,
            x="Sales",
            hue="Delivery Risk",
            bins=30,
            element="step",
            stat="density",
            common_norm=False,
            palette={"No Late-Delivery Risk": "#2E8B57", "Late-Delivery Risk": "#D9534F"},
            ax=ax
        )
        ax.set_title("Sales Density Distribution by Delivery Risk")
        ax.set_xlabel("Sales")
        ax.set_ylabel("Density")
        st.pyplot(fig)
        plt.close(fig)

    with h_col2:
        st.info(
            "**What it shows:** The normalized density distribution of order sales for each "
            "delivery risk class.\n\n"
            "**Observation:** Sales is strongly right-skewed with a long tail of high-value orders, "
            "and the two class curves follow nearly identical shapes.\n\n"
            "**Meaning for classification:** Order size by itself is a weak discriminant between "
            "classes, confirming that the model must rely on combined logistical and operational features."
        )

    st.subheader("3. Box Plot")
    b_col1, b_col2 = st.columns([2, 1])

    with b_col1:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.boxplot(
            data=visual_df,
            x="Delivery Risk",
            y="Days for shipment (scheduled)",
            hue="Delivery Risk",
            palette={"No Late-Delivery Risk": "#2E8B57", "Late-Delivery Risk": "#D9534F"},
            legend=False,
            ax=ax
        )
        ax.set_title("Scheduled Shipping Days by Delivery Risk")
        ax.set_xlabel("Delivery Risk")
        ax.set_ylabel("Scheduled Shipping Days")
        st.pyplot(fig)
        plt.close(fig)

    with b_col2:
        st.info(
            "**What it shows:** The distribution of scheduled shipping days (discrete values "
            "tied to shipping mode) across delivery risk classes.\n\n"
            "**Observation:** In the *No Late-Delivery Risk* group, the majority of orders are "
            "concentrated at 4 days, making the box collapse into a flat line (IQR = 0) with "
            "0, 1, and 2 days shown as outliers. In contrast, the *Late-Delivery Risk* group "
            "spans 1 to 4 days with a median of 2 days.\n\n"
            "**Meaning for classification:** Shorter promised shipping windows (0–2 days) are "
            "much more strongly associated with late-delivery risk, making scheduled shipping "
            "days and shipping mode highly informative predictors."
        )
# ===================================================
# TAB 3 - DATA PRE-PROCESSING
# ===================================================

with tab3:
    st.header("Data Pre-processing & Leakage Prevention")

    st.subheader("1. Missing Values & Imputation (Before vs. After)")
    missing_before = pd.DataFrame({
        "Column": df.columns,
        "Missing Before": [int(df[c].isna().sum()) for c in df.columns],
        "Missing %": [df[c].isna().mean() for c in df.columns]
    }).sort_values(by="Missing Before", ascending=False)

    st.dataframe(
        missing_before,
        hide_index=True,
        use_container_width=True,
        column_config={"Missing %": st.column_config.NumberColumn(format="%.2%%")}
    )

    num_before_after = pd.DataFrame({
        "Numeric Feature": NUMERIC_FEATURES,
        "Train Missing Before": [int(X_train[c].isna().sum()) for c in NUMERIC_FEATURES],
        "Train Median (Fill Value)": [round(float(X_train[c].median()), 4) for c in NUMERIC_FEATURES],
        "Missing After Imputation": [0] * len(NUMERIC_FEATURES)
    })
    st.dataframe(num_before_after, hide_index=True, use_container_width=True)
    st.caption(
        "Median imputation is used for numeric variables to resist skew/outliers, and "
        "most-frequent imputation is used for categorical variables—fitted strictly on X_train."
    )

    st.subheader("2. Categorical Encoding (Before vs. After)")
    enc_summary = pd.DataFrame({
        "Categorical Feature": CATEGORICAL_FEATURES,
        "Unique Categories (Before)": [int(X_train[c].nunique(dropna=True)) for c in CATEGORICAL_FEATURES],
        "Encoding Method": ["OneHotEncoder(handle_unknown='ignore')"] * len(CATEGORICAL_FEATURES)
    })
    st.dataframe(enc_summary, hide_index=True, use_container_width=True)

    fitted_prep_preview = preprocessor.fit(X_train, y_train)
    transformed_col_count = len(fitted_prep_preview.get_feature_names_out())
    st.caption(
        f"Before encoding: {len(SELECTED_FEATURES)} raw features "
        f"({len(CATEGORICAL_FEATURES)} categorical + {len(NUMERIC_FEATURES)} numeric). "
        f"After preprocessing & one-hot encoding: {transformed_col_count} model features."
    )

    st.subheader("3. Correlation Heatmap & Scale Check")
    corr_matrix = df[NUMERIC_FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Matrix (Numeric Features & Target)")
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "**What it shows:** Pairwise Pearson correlation coefficients among the numeric "
        "features and the target variable (`Late_delivery_risk`).\n\n"
        "**Observation:** `Days for shipment (scheduled)` shows a moderate negative "
        "correlation (`-0.37`) with `Late_delivery_risk`, while strong positive correlations "
        "appear between `Sales per customer` and `Sales` (`0.99`), `Product Price` and "
        "`Sales` (`0.79`), `Product Price` and `Sales per customer` (`0.78`), and "
        "`Order Item Discount` and `Order Item Discount Rate` (`0.65`).\n\n"
        "**Meaning for preprocessing & modeling:** Shorter scheduled shipping windows "
        "align with higher late-delivery risk, while tree-based `RandomForestClassifier` "
        "splits do not require feature scaling despite differing numeric ranges."
    )

    scale_df = (
        df[NUMERIC_FEATURES]
        .agg(["min", "max", "mean", "std"])
        .T
        .reset_index()
        .rename(columns={"index": "Feature"})
    )
    st.dataframe(scale_df, hide_index=True, use_container_width=True)

    st.info(
        "Scale Check Decision: Numeric features have different units and scales, but "
        "Random Forest splits nodes using thresholds on individual features rather than "
        "Euclidean distances. Therefore, feature scaling/normalization is not required "
        "for Random Forest, while imputation and one-hot encoding run inside the Pipeline."
    )


# ===================================================
# TAB 4 - FEATURE IMPORTANCE (FITTED ON TRAIN SET ONLY)
# ===================================================

with tab4:
    st.header("Feature Importance (Training Set)")

    fitted_prep = model.named_steps["preprocessor"]
    fitted_rf = model.named_steps["classifier"]

    all_transformed_names = fitted_prep.get_feature_names_out()
    transformed_imp_df = pd.DataFrame({
        "Transformed Feature": all_transformed_names,
        "Importance": fitted_rf.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    agg_importance = {}
    for feat in NUMERIC_FEATURES:
        agg_importance[feat] = float(
            transformed_imp_df.loc[
                transformed_imp_df["Transformed Feature"] == f"numeric__{feat}",
                "Importance"
            ].sum()
        )

    ohe = fitted_prep.named_transformers_["categorical"].named_steps["encoder"]
    ohe_names = ohe.get_feature_names_out(CATEGORICAL_FEATURES)
    ohe_importances = fitted_rf.feature_importances_[len(NUMERIC_FEATURES):]

    for feat in CATEGORICAL_FEATURES:
        mask = np.array([name.startswith(f"{feat}_") for name in ohe_names])
        agg_importance[feat] = float(ohe_importances[mask].sum())

    importance_df = (
        pd.DataFrame({
            "Feature": list(agg_importance.keys()),
            "Aggregated Importance": list(agg_importance.values())
        })
        .sort_values(by="Aggregated Importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.index = importance_df.index + 1
    importance_df.index.name = "Rank"

    st.dataframe(
        importance_df,
        use_container_width=True,
        column_config={"Aggregated Importance": st.column_config.NumberColumn(format="%.4f")}
    )

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.barplot(
        data=importance_df,
        x="Aggregated Importance",
        y="Feature",
        hue="Feature",
        palette="viridis",
        legend=False,
        ax=ax
    )
    ax.set_title("Random Forest Feature Importance (Computed on X_train)")
    ax.set_xlabel("Aggregated Importance")
    ax.set_ylabel("Feature")
    st.pyplot(fig)
    plt.close(fig)

    top3 = importance_df.head(3)["Feature"].tolist()
    bot3 = importance_df.tail(3)["Feature"].tolist()
    st.write(
        f"Top 3 predictors: **{', '.join(top3)}**. "
        f"Lowest 3 predictors: **{', '.join(bot3)}**. "
        "Importances are aggregated across one-hot categories for categorical variables "
        "and computed strictly on the training fold to prevent leakage."
    )

    with st.expander("Top 20 Encoded Features"):
        st.dataframe(transformed_imp_df.head(20), hide_index=True, use_container_width=True)


# ===================================================
# TAB 5 - CLASSIFICATION MODEL
# ===================================================

with tab5:
    st.header("Classification Model Evaluation")

    main_col, side_col = st.columns([2, 1])

    with main_col:
        st.write(
            "Model: **RandomForestClassifier** (`n_estimators=150`, `max_depth=18`, "
            "`min_samples_leaf=2`, `class_weight='balanced'`, `random_state=42`) "
            "with an 80/20 stratified split. Chosen over kNN because it handles mixed "
            "categorical and numeric features naturally without distance scaling and "
            "provides interpretable feature importances."
        )

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No Risk (0)", "Late Risk (1)"],
            yticklabels=["No Risk (0)", "Late Risk (1)"],
            ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix (Test Set)")
        st.pyplot(fig)
        plt.close(fig)

        report_dict = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["No Late-Delivery Risk", "Late-Delivery Risk"],
            output_dict=True,
            zero_division=0
        )
        st.dataframe(pd.DataFrame(report_dict).T, use_container_width=True)

    with side_col:
        st.subheader("Test-Set Performance")
        st.metric("Accuracy", f"{accuracy:.2%}")
        st.metric("Error Rate (1 - Accuracy)", f"{error_rate:.2%}")
        st.metric("Train Rows", f"{len(X_train):,}")
        st.metric("Test Rows", f"{len(X_test):,}")


# ===================================================
# TAB 6 - PREDICTION INTERFACE
# ===================================================

with tab6:
    st.header("Make a Prediction")

    pred_col, perf_col = st.columns([2.5, 1])

    with perf_col:
        st.subheader("Model Reliability")
        st.metric("Test Accuracy", f"{accuracy:.2%}")
        st.metric("Test Error Rate", f"{error_rate:.2%}")

with pred_col:
    st.subheader("Shipping & Region Selection (Updates Live)")
    d1, d2 = st.columns(2)

    with d1:
        selected_market = st.selectbox(
            "Market",
            sorted(df["Market"].dropna().unique().tolist())
        )
        market_df = df[df["Market"] == selected_market]

        selected_region = st.selectbox(
            "Order Region",
            sorted(market_df["Order Region"].dropna().unique().tolist())
        )
        region_df = market_df[market_df["Order Region"] == selected_region]

        selected_country = st.selectbox(
            "Order Country",
            sorted(region_df["Order Country"].dropna().unique().tolist())
        )

    with d2:
        shipping_mode = st.selectbox(
            "Shipping Mode",
            sorted(df["Shipping Mode"].dropna().unique().tolist())
        )
        sched_days_opts = sorted(
            df.loc[df["Shipping Mode"] == shipping_mode, "Days for shipment (scheduled)"]
            .dropna().astype(int).unique().tolist()
        )
        if not sched_days_opts:
            sched_days_opts = [0]

        if len(sched_days_opts) == 1:
            st.number_input(
                "Days for shipment (scheduled)",
                min_value=sched_days_opts[0],
                max_value=sched_days_opts[0],
                value=sched_days_opts[0],
                disabled=True
            )
            selected_sched_days = sched_days_opts[0]
        else:
            selected_sched_days = st.select_slider(
                "Days for shipment (scheduled)",
                options=sched_days_opts,
                value=sched_days_opts[0]
            )

    with st.form("prediction_form"):
        user_input = {
            "Market": selected_market,
            "Order Region": selected_region,
            "Order Country": selected_country,
            "Shipping Mode": shipping_mode,
            "Days for shipment (scheduled)": selected_sched_days,
        }
        f1, f2 = st.columns(2)

        with f1:
            user_input["Type"] = st.selectbox(
                "Payment Type",
                sorted(df["Type"].dropna().unique().tolist())
            )
            user_input["Category Name"] = st.selectbox(
                "Category Name",
                sorted(df["Category Name"].dropna().unique().tolist())
            )
            user_input["Customer Segment"] = st.selectbox(
                "Customer Segment",
                sorted(df["Customer Segment"].dropna().unique().tolist())
            )

        with f2:
            user_input["Order Status"] = st.selectbox(
                "Order Status",
                sorted(df["Order Status"].dropna().unique().tolist())
            )
            user_input["Benefit per order"] = st.number_input(
                "Benefit per order",
                min_value=float(df["Benefit per order"].min()),
                max_value=float(df["Benefit per order"].max()),
                value=float(df["Benefit per order"].median()),
                step=1.0,
                format="%.2f"
            )
            user_input["Sales per customer"] = st.number_input(
                "Sales per customer",
                min_value=float(df["Sales per customer"].min()),
                max_value=float(df["Sales per customer"].max()),
                value=float(df["Sales per customer"].median()),
                step=1.0,
                format="%.2f"
            )
            user_input["Order Item Discount"] = st.number_input(
                "Order Item Discount",
                min_value=float(df["Order Item Discount"].min()),
                max_value=float(df["Order Item Discount"].max()),
                value=float(df["Order Item Discount"].median()),
                step=1.0,
                format="%.2f"
            )
            user_input["Order Item Discount Rate"] = st.slider(
                "Order Item Discount Rate",
                min_value=float(df["Order Item Discount Rate"].min()),
                max_value=float(df["Order Item Discount Rate"].max()),
                value=float(df["Order Item Discount Rate"].median()),
                step=0.01,
                format="%.2f"
            )
            qty_opts = sorted(df["Order Item Quantity"].dropna().astype(int).unique().tolist())
            qty_med = int(df["Order Item Quantity"].median())
            user_input["Order Item Quantity"] = st.select_slider(
                "Order Item Quantity",
                options=qty_opts,
                value=qty_med if qty_med in qty_opts else qty_opts[0]
            )
            user_input["Product Price"] = st.number_input(
                "Product Price",
                min_value=float(df["Product Price"].min()),
                max_value=float(df["Product Price"].max()),
                value=float(df["Product Price"].median()),
                step=1.0,
                format="%.2f"
            )
            user_input["Sales"] = st.number_input(
                "Sales",
                min_value=float(df["Sales"].min()),
                max_value=float(df["Sales"].max()),
                value=float(df["Sales"].median()),
                step=1.0,
                format="%.2f"
            )

        submitted = st.form_submit_button(
            "Predict Late-Delivery Risk",
            type="primary",
            use_container_width=True
        )

        if submitted:
            input_df = pd.DataFrame([user_input], columns=SELECTED_FEATURES)
            pred_class = int(model.predict(input_df)[0])
            probs = model.predict_proba(input_df)[0]
            class_probs = dict(zip(model.named_steps["classifier"].classes_, probs))

            if pred_class == 1:
                st.error("⚠️ High Risk of Late Delivery (Class 1)")
            else:
                st.success("✅ Low Risk of Late Delivery (Class 0)")

            p_col1, p_col2 = st.columns(2)
            p_col1.metric("No-Risk Probability (0)", f"{class_probs.get(0, 0.0):.2%}")
            p_col2.metric("Late-Risk Probability (1)", f"{class_probs.get(1, 0.0):.2%}")
