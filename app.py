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
# CONSTANTS
# ===================================================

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
    """
    Repairs common encoding problems such as:
    MÃ©xico -> México
    TurquÃ­a -> Turquía
    """
    if not isinstance(value, str):
        return value

    value = value.strip()

    try:
        if any(symbol in value for symbol in ["Ã", "Â", "�"]):
            value = value.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    return value.strip()


def normalize_country_key(value):
    """
    Converts country names to a simplified comparison key.
    Example: México -> mexico
    """
    value = repair_text(value)

    if not isinstance(value, str):
        return value

    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )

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

    return COUNTRY_TRANSLATIONS.get(
        normalized_key,
        repaired_value
    )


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

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "The following required columns are missing from the dataset: "
            + ", ".join(missing_columns)
        )

    data = data[required_columns].copy()

    text_columns = data.select_dtypes(
        include="object"
    ).columns

    for column in text_columns:
        data[column] = data[column].apply(repair_text)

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
            "South of USA ": "Southern United States",
            "West of USA": "Western United States",
            "West of USA ": "Western United States",
            "East of USA": "Eastern United States",
            "US Center": "Central United States",
            "US Center ": "Central United States"
        })
    )

    data["Order Country"] = (
        data["Order Country"]
        .apply(translate_country)
    )

    numeric_columns = [TARGET] + NUMERIC_FEATURES

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(subset=[TARGET])

    data[TARGET] = data[TARGET].astype(int)

    data = data.drop_duplicates().reset_index(drop=True)

    return data


try:
    df = load_data()

except FileNotFoundError:
    st.error(
        "Dataset file could not be found. Make sure that "
        "'data/DataCoSupplyChain_clean.csv' exists."
    )
    st.stop()

except pd.errors.EmptyDataError:
    st.error(
        "The dataset file is empty. Recreate "
        "'DataCoSupplyChain_clean.csv' before running the app."
    )
    st.stop()

except ValueError as error:
    st.error(str(error))
    st.stop()


# ===================================================
# TRAINING AND TEST DATA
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


# ===================================================
# PREPROCESSING AND MODEL
# ===================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ]
)


@st.cache_resource(show_spinner="Training the classification model...")
def train_model(
    training_features,
    training_target,
    test_features,
    test_target
):
    classification_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=18,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced"
                )
            )
        ]
    )

    classification_pipeline.fit(
        training_features,
        training_target
    )

    test_predictions = classification_pipeline.predict(
        test_features
    )

    model_accuracy = accuracy_score(
        test_target,
        test_predictions
    )

    model_error_rate = 1 - model_accuracy

    return (
        classification_pipeline,
        test_predictions,
        model_accuracy,
        model_error_rate
    )


model, y_pred, accuracy, error_rate = train_model(
    X_train,
    y_train,
    X_test,
    y_test
)


# ===================================================
# TABS
# ===================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Visualization",
        "3. Preprocessing",
        "4. Feature Importance",
        "5. Classification Model",
        "6. Prediction"
    ]
)


# ===================================================
# TAB 1 - DATA OVERVIEW
# ===================================================

with tab1:
    st.header("Dataset Overview")

    st.write(
        """
        This project predicts whether an order is at risk of late
        delivery. Each row represents an order item from the supply-chain
        dataset. The target variable is `Late_delivery_risk`, where
        `0` represents no late-delivery risk and `1` represents
        late-delivery risk.
        """
    )

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric(
        "Rows",
        f"{df.shape,}"
    )

    metric_col2.metric(
        "Columns",
        df.shape[1]
    )

    metric_col3.metric(
        "Predictive Variables",
        len(SELECTED_FEATURES)
    )

    st.subheader("Dataset Preview")
    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    overview_col1, overview_col2 = st.columns(2)

    with overview_col1:
        st.subheader("Target Variable")

        target_description = pd.DataFrame(
            {
                "Target value": [0, 1],
                "Meaning": [
                    "No late-delivery risk",
                    "Late-delivery risk"
                ]
            }
        )

        st.dataframe(
            target_description,
            hide_index=True,
            use_container_width=True
        )

    with overview_col2:
        st.subheader("Predictive Variables")

        feature_description = pd.DataFrame(
            {
                "Feature type": [
                    "Categorical",
                    "Numeric"
                ],
                "Number of variables": [
                    len(CATEGORICAL_FEATURES),
                    len(NUMERIC_FEATURES)
                ]
            }
        )

        st.dataframe(
            feature_description,
            hide_index=True,
            use_container_width=True
        )

    st.subheader("Data Types")

    data_types = (
        df.dtypes
        .astype(str)
        .rename("Data Type")
        .reset_index()
        .rename(columns={"index": "Variable"})
    )

    st.dataframe(
        data_types,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Summary Statistics")

    st.dataframe(
        df[NUMERIC_FEATURES + [TARGET]]
        .describe()
        .transpose(),
        use_container_width=True
    )

    st.subheader("Target Class Distribution")

    target_counts = (
        df[TARGET]
        .value_counts()
        .sort_index()
    )

    target_labels = {
        0: "No Late-Delivery Risk",
        1: "Late-Delivery Risk"
    }

    plot_target = df.copy()

    plot_target["Delivery Risk"] = (
        plot_target[TARGET]
        .map(target_labels)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.countplot(
        data=plot_target,
        x="Delivery Risk",
        hue="Delivery Risk",
        palette=["#2E8B57", "#D9534F"],
        legend=False,
        ax=ax
    )

    ax.set_title("Distribution of the Target Classes")
    ax.set_xlabel("Target Class")
    ax.set_ylabel("Number of Orders")

    st.pyplot(fig)
    plt.close(fig)

    class_zero_percentage = (
        target_counts.get(0, 0) / len(df)
    )

    class_one_percentage = (
        target_counts.get(1, 0) / len(df)
    )

    st.info(
        f"No-risk orders represent {class_zero_percentage:.1%} of the "
        f"dataset, while late-risk orders represent "
        f"{class_one_percentage:.1%}. Stratified train-test splitting "
        f"is used to preserve this distribution."
    )


# ===================================================
# TAB 2 - VISUALIZATION
# ===================================================

with tab2:
    st.header("Data Visualization")

    visual_df = df.copy()

    visual_df["Delivery Risk"] = (
        visual_df[TARGET]
        .map({
            0: "No Late-Delivery Risk",
            1: "Late-Delivery Risk"
        })
    )

    st.subheader("Scatter Plot")

    scatter_sample = visual_df.sample(
        n=min(5000, len(visual_df)),
        random_state=42
    )

    scatter_col1, scatter_col2 = st.columns(
        [2, 1]
    )

    with scatter_col1:
        fig, ax = plt.subplots(figsize=(9, 5))

        sns.scatterplot(
            data=scatter_sample,
            x="Sales",
            y="Benefit per order",
            hue="Delivery Risk",
            alpha=0.45,
            palette={
                "No Late-Delivery Risk": "#2E8B57",
                "Late-Delivery Risk": "#D9534F"
            },
            ax=ax
        )

        ax.set_title(
            "Sales and Benefit per Order by Delivery-Risk Class"
        )

        ax.set_xlabel("Sales")
        ax.set_ylabel("Benefit per Order")

        st.pyplot(fig)
        plt.close(fig)

    with scatter_col2:
        st.info(
            "The scatter plot compares sales with benefit per order. "
            "The two risk classes overlap across much of the plot, which "
            "suggests that sales and profit alone may not completely "
            "separate late-risk orders. Negative benefit values also "
            "show that some orders produce a loss."
        )

    st.subheader("Histogram")

    histogram_col1, histogram_col2 = st.columns(
        [2, 1]
    )

    with histogram_col1:
        fig, ax = plt.subplots(figsize=(9, 5))

        sns.histplot(
            data=visual_df,
            x="Sales",
            hue="Delivery Risk",
            bins=30,
            element="step",
            stat="density",
            common_norm=False,
            palette={
                "No Late-Delivery Risk": "#2E8B57",
                "Late-Delivery Risk": "#D9534F"
            },
            ax=ax
        )

        ax.set_title(
            "Sales Distribution by Delivery-Risk Class"
        )

        ax.set_xlabel("Sales")
        ax.set_ylabel("Density")

        st.pyplot(fig)
        plt.close(fig)

    with histogram_col2:
        st.info(
            "The histogram shows the sales-value distribution for both "
            "target classes. The distributions can be compared to see "
            "whether late-risk orders are concentrated in particular "
            "sales ranges. Strong overlap means sales should be combined "
            "with logistical and categorical predictors."
        )

    st.subheader("Box Plot")

    box_col1, box_col2 = st.columns(
        [2, 1]
    )

    with box_col1:
        fig, ax = plt.subplots(figsize=(9, 5))

        sns.boxplot(
            data=visual_df,
            x="Delivery Risk",
            y="Days for shipment (scheduled)",
            hue="Delivery Risk",
            palette={
                "No Late-Delivery Risk": "#2E8B57",
                "Late-Delivery Risk": "#D9534F"
            },
            legend=False,
            ax=ax
        )

        ax.set_title(
            "Scheduled Shipping Days Across Target Classes"
        )

        ax.set_xlabel("Target Class")
        ax.set_ylabel("Scheduled Shipping Days")

        st.pyplot(fig)
        plt.close(fig)

    with box_col2:
        st.info(
            "The box plot compares scheduled shipping duration between "
            "the two target classes. Differences in medians and ranges "
            "indicate whether delivery scheduling contributes to the "
            "classification decision. This variable is known when the "
            "shipping method is selected and can therefore be used as "
            "a predictor."
        )


# ===================================================
# TAB 3 - PREPROCESSING
# ===================================================

with tab3:
    st.header("Data Preprocessing")

    st.subheader("1. Missing-Value Detection")

    missing_values = pd.DataFrame(
        {
            "Variable": df.columns,
            "Missing Values": [
                df[column].isna().sum()
                for column in df.columns
            ],
            "Missing Percentage": [
                df[column].isna().mean()
                for column in df.columns
            ]
        }
    )

    missing_values = missing_values.sort_values(
        by="Missing Values",
        ascending=False
    )

    st.dataframe(
        missing_values,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Missing Percentage": st.column_config.NumberColumn(
                format="%.2%%"
            )
        }
    )

    st.write(
        """
        Numeric missing values are handled with median imputation.
        Categorical missing values are handled with the most frequent
        category. These imputers are fitted only on the training data
        inside the scikit-learn Pipeline, which prevents data leakage.
        """
    )

    st.subheader("Before and After Imputation")

    imputation_example = pd.DataFrame(
        {
            "Variable": NUMERIC_FEATURES,
            "Missing Before": [
                X_train[column].isna().sum()
                for column in NUMERIC_FEATURES
            ],
            "Training Median": [
                X_train[column].median()
                for column in NUMERIC_FEATURES
            ],
            "Missing After": [0] * len(NUMERIC_FEATURES)
        }
    )

    st.dataframe(
        imputation_example,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("2. Categorical Encoding")

    encoding_example = pd.DataFrame(
        {
            "Original variable": CATEGORICAL_FEATURES,
            "Number of categories in training data": [
                X_train[column].nunique(dropna=True)
                for column in CATEGORICAL_FEATURES
            ],
            "Method": [
                "One-hot encoding"
                for _ in CATEGORICAL_FEATURES
            ]
        }
    )

    st.dataframe(
        encoding_example,
        hide_index=True,
        use_container_width=True
    )

    st.write(
        """
        Categorical predictors are converted into binary indicator
        variables with OneHotEncoder. The encoder uses
        `handle_unknown='ignore'`, so an unseen category entered by a
        user does not cause the prediction pipeline to fail. The encoder
        is also fitted only on the training set.
        """
    )

    st.subheader("3. Correlation Analysis")

    correlation_columns = NUMERIC_FEATURES + [TARGET]

    correlation_matrix = (
        df[correlation_columns]
        .corr()
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        "Correlation Heatmap for Numeric Variables"
    )

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        """
        The heatmap identifies relationships among numeric predictors
        and helps detect potentially redundant variables. Correlation
        analysis is exploratory and does not alter the model data.
        """
    )

    st.subheader("Scale Check and Normalization Decision")

    scale_summary = (
        df[NUMERIC_FEATURES]
        .agg(["min", "max", "mean", "std"])
        .transpose()
        .reset_index()
        .rename(columns={"index": "Variable"})
    )

    st.dataframe(
        scale_summary,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "The numeric predictors have different ranges. However, the "
        "selected Random Forest model makes tree-based splits and does "
        "not require distance-based comparisons. Standardization is "
        "therefore not applied. Imputation and categorical encoding are "
        "still performed inside the leakage-free training pipeline."
    )


# ===================================================
# TAB 4 - FEATURE IMPORTANCE
# ===================================================

with tab4:
    st.header("Feature Importance and Selection")

    fitted_preprocessor = (
        model.named_steps["preprocessor"]
    )

    fitted_classifier = (
        model.named_steps["classifier"]
    )

    transformed_feature_names = (
        fitted_preprocessor.get_feature_names_out()
    )

    transformed_importance = pd.DataFrame(
        {
            "Transformed Feature": transformed_feature_names,
            "Importance": fitted_classifier.feature_importances_
        }
    ).sort_values(
        by="Importance",
        ascending=False
    )

    original_feature_importance = {}

    for feature in NUMERIC_FEATURES:
        matched_importance = transformed_importance.loc[
            transformed_importance["Transformed Feature"]
            == f"numeric__{feature}",
            "Importance"
        ].sum()

        original_feature_importance[feature] = matched_importance

    encoder = (
        fitted_preprocessor
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    encoded_names = encoder.get_feature_names_out(
        CATEGORICAL_FEATURES
    )

    encoded_importances = fitted_classifier.feature_importances_[
        len(NUMERIC_FEATURES):
    ]

    for feature in CATEGORICAL_FEATURES:
        feature_mask = np.array(
            [
                encoded_name.startswith(f"{feature}_")
                for encoded_name in encoded_names
            ]
        )

        original_feature_importance[feature] = (
            encoded_importances[feature_mask].sum()
        )

    importance_df = pd.DataFrame(
        {
            "Feature": list(
                original_feature_importance.keys()
            ),
            "Importance": list(
                original_feature_importance.values()
            )
        }
    ).sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    importance_df.index = importance_df.index + 1
    importance_df.index.name = "Rank"

    st.subheader("Sorted Feature-Importance Table")

    st.dataframe(
        importance_df,
        use_container_width=True,
        column_config={
            "Importance": st.column_config.NumberColumn(
                format="%.4f"
            )
        }
    )

    st.subheader("Feature-Importance Bar Chart")

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="viridis",
        legend=False,
        ax=ax
    )

    ax.set_title(
        "Random Forest Feature Importance"
    )

    ax.set_xlabel("Aggregated Importance")
    ax.set_ylabel("Original Predictive Variable")

    st.pyplot(fig)
    plt.close(fig)

    most_important_features = (
        importance_df.head(3)["Feature"].tolist()
    )

    least_important_features = (
        importance_df.tail(3)["Feature"].tolist()
    )

    st.write(
        f"The three most important original predictors are "
        f"**{', '.join(most_important_features)}**. The three least "
        f"important predictors are **{', '.join(least_important_features)}**. "
        f"Categorical importance is aggregated across all one-hot encoded "
        f"levels of each original variable."
    )

    with st.expander(
        "Show the 20 most important encoded features"
    ):
        st.dataframe(
            transformed_importance.head(20),
            hide_index=True,
            use_container_width=True
        )


# ===================================================
# TAB 5 - CLASSIFICATION MODEL
# ===================================================

with tab5:
    st.header("Classification Model")

    st.write(
        """
        The dataset is split into 80% training data and 20% test data
        with a fixed random state. Stratification preserves the target
        distribution. All learned preprocessing operations are fitted
        only on the training portion through a Pipeline.
        """
    )

    model_col1, model_col2, model_col3 = st.columns(3)

    model_col1.metric(
        "Training Records",
        f"{len(X_train):,}"
    )

    model_col2.metric(
        "Test Records",
        f"{len(X_test):,}"
    )

    model_col3.metric(
        "Algorithm",
        "Random Forest"
    )

    score_col1, score_col2 = st.columns(2)

    score_col1.metric(
        "Test Accuracy",
        f"{accuracy:.2%}"
    )

    score_col2.metric(
        "Test Error Rate",
        f"{error_rate:.2%}"
    )

    st.write(
        """
        Random Forest was selected because it can model nonlinear
        relationships, works well with mixed numeric and encoded
        categorical predictors, provides feature-importance values,
        and does not require feature scaling.
        """
    )

    st.subheader("Confusion Matrix")

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "No Risk",
            "Late Risk"
        ],
        yticklabels=[
            "No Risk",
            "Late Risk"
        ],
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("Test-Set Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "No Late-Delivery Risk",
            "Late-Delivery Risk"
        ],
        output_dict=True,
        zero_division=0
    )

    report_df = (
        pd.DataFrame(report)
        .transpose()
    )

    st.dataframe(
        report_df,
        use_container_width=True
    )


# ===================================================
# TAB 6 - PREDICTION
# ===================================================

with tab6:
    st.header("Make a Prediction")

    st.write(
        """
        Enter the known order and shipping information below. The same
        preprocessing pipeline used during training will automatically
        prepare the input before prediction.
        """
    )

    with st.form("prediction_form"):
        user_data = {}

        form_col1, form_col2 = st.columns(2)

        with form_col1:
            user_data["Type"] = st.selectbox(
                "Payment Type",
                sorted(
                    df["Type"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            user_data["Category Name"] = st.selectbox(
                "Product Type",
                sorted(
                    df["Category Name"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            user_data["Customer Segment"] = st.selectbox(
                "Customer Segment",
                sorted(
                    df["Customer Segment"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            selected_market = st.selectbox(
                "Global Market",
                sorted(
                    df["Market"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            user_data["Market"] = selected_market

            market_rows = df[
                df["Market"] == selected_market
            ]

            available_regions = sorted(
                market_rows["Order Region"]
                .dropna()
                .unique()
                .tolist()
            )

            selected_region = st.selectbox(
                "Region",
                available_regions
            )

            user_data["Order Region"] = selected_region

            region_rows = market_rows[
                market_rows["Order Region"]
                == selected_region
            ]

            available_countries = sorted(
                region_rows["Order Country"]
                .dropna()
                .unique()
                .tolist()
            )

            selected_country = st.selectbox(
                "Country",
                available_countries
            )

            user_data["Order Country"] = selected_country

            shipping_mode = st.selectbox(
                "Shipping Mode",
                sorted(
                    df["Shipping Mode"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            user_data["Shipping Mode"] = shipping_mode

            shipping_day_options = sorted(
                df.loc[
                    df["Shipping Mode"] == shipping_mode,
                    "Days for shipment (scheduled)"
                ]
                .dropna()
                .astype(int)
                .unique()
                .tolist()
            )

            if not shipping_day_options:
                shipping_day_options = [0]

            if len(shipping_day_options) == 1:
                selected_shipping_days = shipping_day_options[0]

                st.number_input(
                    "Scheduled Shipping Days",
                    min_value=selected_shipping_days,
                    max_value=selected_shipping_days,
                    value=selected_shipping_days,
                    disabled=True
                )

            else:
                selected_shipping_days = st.select_slider(
                    "Scheduled Shipping Days",
                    options=shipping_day_options,
                    value=shipping_day_options[0]
                )

            user_data[
                "Days for shipment (scheduled)"
            ] = selected_shipping_days

        with form_col2:
            user_data["Order Status"] = st.selectbox(
                "Order Status",
                sorted(
                    df["Order Status"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            user_data["Benefit per order"] = st.number_input(
                "Benefit per Order",
                min_value=float(
                    df["Benefit per order"].min()
                ),
                max_value=float(
                    df["Benefit per order"].max()
                ),
                value=float(
                    df["Benefit per order"].median()
                ),
                step=1.0,
                format="%.2f"
            )

            user_data["Sales per customer"] = st.number_input(
                "Sales per Customer",
                min_value=float(
                    df["Sales per customer"].min()
                ),
                max_value=float(
                    df["Sales per customer"].max()
                ),
                value=float(
                    df["Sales per customer"].median()
                ),
                step=1.0,
                format="%.2f"
            )

            user_data["Order Item Discount"] = st.number_input(
                "Order Item Discount",
                min_value=float(
                    df["Order Item Discount"].min()
                ),
                max_value=float(
                    df["Order Item Discount"].max()
                ),
                value=float(
                    df["Order Item Discount"].median()
                ),
                step=1.0,
                format="%.2f"
            )

            discount_rate_min = float(
                df["Order Item Discount Rate"].min()
            )

            discount_rate_max = float(
                df["Order Item Discount Rate"].max()
            )

            discount_rate_default = float(
                df["Order Item Discount Rate"].median()
            )

            user_data[
                "Order Item Discount Rate"
            ] = st.slider(
                "Order Item Discount Rate",
                min_value=discount_rate_min,
                max_value=discount_rate_max,
                value=discount_rate_default,
                step=0.01,
                format="%.2f"
            )

            quantity_values = sorted(
                df["Order Item Quantity"]
                .dropna()
                .astype(int)
                .unique()
                .tolist()
            )

            user_data["Order Item Quantity"] = st.select_slider(
                "Order Item Quantity",
                options=quantity_values,
                value=int(
                    df["Order Item Quantity"].median()
                )
                if int(
                    df["Order Item Quantity"].median()
                ) in quantity_values
                else quantity_values[0]
            )

            user_data["Product Price"] = st.number_input(
                "Product Price",
                min_value=float(
                    df["Product Price"].min()
                ),
                max_value=float(
                    df["Product Price"].max()
                ),
                value=float(
                    df["Product Price"].median()
                ),
                step=1.0,
                format="%.2f"
            )

            user_data["Sales"] = st.number_input(
                "Total Sales",
                min_value=float(
                    df["Sales"].min()
                ),
                max_value=float(
                    df["Sales"].max()
                ),
                value=float(
                    df["Sales"].median()
                ),
                step=1.0,
                format="%.2f"
            )

        submitted = st.form_submit_button(
            "Predict Late-Delivery Risk",
            type="primary",
            use_container_width=True
        )

    if submitted:
        input_df = pd.DataFrame(
            [user_data],
            columns=SELECTED_FEATURES
        )

        prediction = int(
            model.predict(input_df)[0]
        )

        probability_values = (
            model.predict_proba(input_df)[0]
        )

        model_classes = (
            model.named_steps["classifier"].classes_
        )

        probability_by_class = dict(
            zip(
                model_classes,
                probability_values
            )
        )

        no_risk_probability = probability_by_class.get(
            0,
            0.0
        )

        late_risk_probability = probability_by_class.get(
            1,
            0.0
        )

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(
                "⚠️ High Risk of Late Delivery"
            )
        else:
            st.success(
                "✅ Low Risk of Late Delivery"
            )

        result_col1, result_col2 = st.columns(2)

        result_col1.metric(
            "No-Delay Probability",
            f"{no_risk_probability:.2%}"
        )

        result_col2.metric(
            "Late-Delivery Probability",
            f"{late_risk_probability:.2%}"
        )

        reliability_col1, reliability_col2 = st.columns(2)

        reliability_col1.metric(
            "Model Test Accuracy",
            f"{accuracy:.2%}"
        )

        reliability_col2.metric(
            "Model Test Error Rate",
            f"{error_rate:.2%}"
        )

        with st.expander("Show Submitted Input"):
            display_input = input_df.rename(
                columns={
                    "Category Name": "Product Type",
                    "Market": "Global Market",
                    "Order Region": "Region",
                    "Order Country": "Country"
                }
            )

            st.dataframe(
                display_input,
                hide_index=True,
                use_container_width=True
            )