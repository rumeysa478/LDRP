import datetime
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from common import (
    CATEGORICAL_FEATURES,
    CV_RESULTS_PATH,
    DATA_PATH,
    DATE_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    SELECTED_FEATURES,
    TARGET,
    build_pipeline,
    load_best_params,
    load_data,
    split_data,
)

# ===================================================
# PAGE CONFIGURATION
# ===================================================

st.set_page_config(
    page_title="Late Delivery Risk Prediction",
    page_icon="📦",
    layout="wide",
)

st.title("📦 Late Delivery Risk Prediction in Supply Chains")
st.caption(
    "An interactive classification application that predicts, at the moment an order "
    "is placed, whether it is at risk of being delivered late."
)

# ===================================================
# CONSTANTS & DATASET METADATA
# ===================================================

DATASET_NAME = "DataCo Smart Supply Chain for Big Data Analysis (60,000-row random sample)"
DATASET_SOURCE_URL = (
    "https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis"
)

CLASS_NAMES = {0: "No Late-Delivery Risk", 1: "Late-Delivery Risk"}
CLASS_COLORS = {"No Late-Delivery Risk": "#2E8B57", "Late-Delivery Risk": "#D9534F"}
TOP_K = 8

# Numeric columns that are shown in the charts (all numeric predictors).
PLOT_NUMERIC = NUMERIC_FEATURES


# ===================================================
# LOAD DATA
# ===================================================

@st.cache_data(show_spinner=False)
def get_data():
    return load_data()


try:
    df = get_data()
except FileNotFoundError:
    st.error(f"Dataset file not found at '{DATA_PATH}'.")
    st.stop()
except (pd.errors.EmptyDataError, ValueError) as error:
    st.error(str(error))
    st.stop()

X_train, X_test, y_train, y_test = split_data(df)

best_params, tuning_info = load_best_params()


# ===================================================
# MODEL (leakage-free Pipeline, trained on the training set only)
# ===================================================

@st.cache_resource(show_spinner="Training the classification model...")
def train_model(_X_train, _y_train, params_json):
    pipeline = build_pipeline(json.loads(params_json))
    pipeline.fit(_X_train, _y_train)
    return pipeline


model = train_model(X_train, y_train, json.dumps(best_params, sort_keys=True))

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1.0 - accuracy

# Reference points that make the accuracy easier to judge.
majority_model = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
baseline_accuracy = accuracy_score(y_test, majority_model.predict(X_test))

mode_rule = y_train.groupby(X_train["Shipping Mode"]).agg(lambda s: int(s.mean() > 0.5))
rule_accuracy = accuracy_score(y_test, X_test["Shipping Mode"].map(mode_rule).fillna(1).astype(int))


@st.cache_resource(show_spinner="Computing feature importances on the training set...")
def compute_importances(_model, _X_train, _y_train, _X_test, _y_test, params_json):
    """All rankings are computed from the TRAINING set only."""
    prep = _model.named_steps["preprocessor"]
    rf = _model.named_steps["classifier"]
    imp = rf.feature_importances_

    # Aggregate one-hot columns back to the original variable.
    aggregated = {}
    for i, feat in enumerate(NUMERIC_FEATURES):
        aggregated[feat] = float(imp[i])
    ohe = prep.named_transformers_["categorical"].named_steps["encoder"]
    offset = len(NUMERIC_FEATURES)
    for feat, cats in zip(CATEGORICAL_FEATURES, ohe.categories_):
        aggregated[feat] = float(imp[offset:offset + len(cats)].sum())
        offset += len(cats)

    rf_df = (
        pd.DataFrame({"Feature": list(aggregated), "RF Importance": list(aggregated.values())})
        .sort_values("RF Importance", ascending=False)
        .reset_index(drop=True)
    )

    encoded_df = (
        pd.DataFrame({"Encoded Feature": prep.get_feature_names_out(), "Importance": imp})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    # Permutation importance on a training subsample (works on the raw columns).
    sub = _X_train.sample(n=min(3000, len(_X_train)), random_state=RANDOM_STATE)
    perm = permutation_importance(
        _model, sub, _y_train.loc[sub.index],
        n_repeats=3, random_state=RANDOM_STATE, scoring="accuracy", n_jobs=1,
    )
    perm_df = (
        pd.DataFrame({
            "Feature": SELECTED_FEATURES,
            "Permutation Importance": perm.importances_mean,
            "Std": perm.importances_std,
        })
        .sort_values("Permutation Importance", ascending=False)
        .reset_index(drop=True)
    )

    # Feature selection: retrain with the top-k features of the training-set ranking.
    top_features = rf_df.head(TOP_K)["Feature"].tolist()
    top_cat = [f for f in top_features if f in CATEGORICAL_FEATURES]
    top_num = [f for f in top_features if f in NUMERIC_FEATURES]
    topk_model = build_pipeline(json.loads(params_json), numeric=top_num, categorical=top_cat)
    topk_model.fit(_X_train[top_features], _y_train)
    topk_accuracy = accuracy_score(_y_test, topk_model.predict(_X_test[top_features]))

    return rf_df, encoded_df, perm_df, top_features, topk_accuracy


rf_df, encoded_df, perm_df, top_features, topk_accuracy = compute_importances(
    model, X_train, y_train, X_test, y_test, json.dumps(best_params, sort_keys=True)
)


# ===================================================
# SIDEBAR - MODEL PERFORMANCE (always visible)
# ===================================================

with st.sidebar:
    st.header("Model Performance")
    st.caption("Random Forest, evaluated on the held-out 20% test set.")
    st.metric("Test Accuracy", f"{accuracy:.2%}")
    st.metric("Test Error Rate (1 - Accuracy)", f"{error_rate:.2%}")
    st.metric("Majority-class baseline", f"{baseline_accuracy:.2%}")
    st.caption(
        "Accuracy is reported honestly, without leakage. Columns that reveal the delivery "
        "outcome are not used (see Tab 1 and Tab 5)."
    )


# ===================================================
# HELPERS
# ===================================================

def prepare_plot_frame():
    frame = df.copy()
    frame["Delivery Risk"] = frame[TARGET].map(CLASS_NAMES)
    return frame


def class_median(column):
    return df.groupby(TARGET)[column].median()


tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data Overview",
    "2. Visualization",
    "3. Preprocessing",
    "4. Feature Importance",
    "5. Classification Model",
    "6. Prediction",
])


# ===================================================
# TAB 1 - DATA OVERVIEW
# ===================================================

with tab1:
    st.header("Dataset Overview & Problem Context")

    st.markdown(
        f"""
        * **Dataset:** {DATASET_NAME}
        * **Source:** [{DATASET_SOURCE_URL}]({DATASET_SOURCE_URL}) (DataCo Global order data; original creators: Constante, Silva & Pereira, 2019 - check the Kaggle page for the license terms).
        * **What each row represents:** one order line item of an online retailer, with its shipping mode, scheduled delivery days, financial values, product category, customer/region attributes and order date.
        * **Why it matters today:** late deliveries raise logistics costs, erode customer trust and disrupt inventory planning in e-commerce and global supply chains. Logistics managers and operations teams can use an early risk estimate to prioritise high-risk shipments or change the shipping mode **before** the order leaves the warehouse.
        * **Target variable:** `{TARGET}` (`0` = no late-delivery risk, `1` = late-delivery risk).
        * **Sampling:** a random sample of 60,000 of the ~180,000 rows (`random_state=42`), created by `prepare_dataset.py`.
        """
    )

    st.warning(
        "**Leakage prevention.** Only information that is known when the order is placed is "
        "used as a predictor. `Days for shipping (real)`, `Delivery Status` and `shipping date` "
        "are excluded because they reveal the outcome. `Order Status` is excluded too: cancelled "
        "and suspected-fraud orders always have a late-risk of 0, so this column carries "
        "outcome-time information."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", f"{df.shape[0]:,}")
    m2.metric("Columns (incl. target)", f"{df.shape[1]}")
    m3.metric("Predictive Variables", f"{len(SELECTED_FEATURES)}")

    st.subheader("Data Preview")
    st.dataframe(df.head(10))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Target & Predictive Variables")
        st.markdown(
            f"""
            * **Target:** `{TARGET}`
            * **Categorical predictors ({len(CATEGORICAL_FEATURES)}):** `{", ".join(CATEGORICAL_FEATURES)}`
            * **Numeric predictors ({len(NUMERIC_FEATURES)}):** `{", ".join(NUMERIC_FEATURES)}`
            * `Order Year/Month/Day/Weekday/Hour` are derived from the order date.
            """
        )
    with c2:
        st.subheader("Data Types")
        dtypes_df = (
            df.dtypes.astype(str).rename("Data Type").reset_index().rename(columns={"index": "Column"})
        )
        st.dataframe(dtypes_df, hide_index=True)

    st.subheader("Summary Statistics (Numeric Variables)")
    st.dataframe(df[NUMERIC_FEATURES + [TARGET]].describe().T)

    st.subheader("Target Class Distribution")
    target_counts = df[TARGET].value_counts().sort_index()
    plot_target = prepare_plot_frame()

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(
        data=plot_target, x="Delivery Risk", hue="Delivery Risk",
        order=list(CLASS_NAMES.values()), palette=CLASS_COLORS, legend=False, ax=ax,
    )
    ax.set_title("Target Class Distribution")
    ax.set_xlabel("Delivery Risk Class")
    ax.set_ylabel("Order Count")
    st.pyplot(fig)
    plt.close(fig)

    p0 = target_counts.get(0, 0) / len(df)
    p1 = target_counts.get(1, 0) / len(df)
    st.info(
        f"Class 0 (no risk) accounts for {p0:.1%} ({target_counts.get(0, 0):,} rows) and class 1 "
        f"(late risk) for {p1:.1%} ({target_counts.get(1, 0):,} rows). The classes are fairly "
        f"balanced, so a model that always predicts the majority class would already reach "
        f"{max(p0, p1):.1%} - this is the baseline our model has to beat. Stratified splitting "
        "keeps this ratio in the training and test sets."
    )


# ===================================================
# TAB 2 - VISUALIZATION
# ===================================================

with tab2:
    st.header("Data Visualization")
    st.caption("Use the select boxes to explore other variables.")

    visual_df = prepare_plot_frame()
    order = list(CLASS_NAMES.values())

    # ---- 1. Scatter plot ----
    st.subheader("1. Scatter Plot")
    sc_col1, sc_col2 = st.columns([2, 1])
    with sc_col1:
        sx, sy = st.columns(2)
        x_var = sx.selectbox("X variable", PLOT_NUMERIC, index=PLOT_NUMERIC.index("Sales"), key="sc_x")
        y_var = sy.selectbox(
            "Y variable", PLOT_NUMERIC, index=PLOT_NUMERIC.index("Benefit per order"), key="sc_y"
        )
        scatter_sample = visual_df.sample(n=min(5000, len(visual_df)), random_state=RANDOM_STATE)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.scatterplot(
            data=scatter_sample, x=x_var, y=y_var, hue="Delivery Risk",
            hue_order=order, alpha=0.45, palette=CLASS_COLORS, ax=ax,
        )
        ax.set_title(f"{x_var} vs. {y_var} by Delivery Risk (5,000-row sample)")
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        st.pyplot(fig)
        plt.close(fig)
    with sc_col2:
        r_xy = df[[x_var, y_var]].corr().iloc[0, 1] if x_var != y_var else 1.0
        mx, my = class_median(x_var), class_median(y_var)
        st.info(
            f"The plot places each order by **{x_var}** and **{y_var}**; colours show the risk "
            f"class. The linear correlation between the two axes is r = {r_xy:.2f}. Median "
            f"{x_var}: {mx.get(0, np.nan):,.1f} (no risk) vs. {mx.get(1, np.nan):,.1f} (late risk); "
            f"median {y_var}: {my.get(0, np.nan):,.1f} vs. {my.get(1, np.nan):,.1f}. When the two "
            "colours overlap almost completely, these two variables cannot separate the classes "
            "on their own, so the model has to combine them with other variables."
        )

    # ---- 2. Histogram ----
    st.subheader("2. Histogram")
    h_col1, h_col2 = st.columns([2, 1])
    with h_col1:
        h_var = st.selectbox("Variable", PLOT_NUMERIC, index=PLOT_NUMERIC.index("Sales"), key="hist_var")
        upper = visual_df[h_var].quantile(0.99)
        hist_df = visual_df[visual_df[h_var] <= upper]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.histplot(
            data=hist_df, x=h_var, hue="Delivery Risk", hue_order=order, bins=30,
            element="step", stat="density", common_norm=False, palette=CLASS_COLORS, ax=ax,
        )
        ax.set_title(f"{h_var}: Density by Delivery Risk (values above the 99th percentile hidden)")
        ax.set_xlabel(h_var)
        ax.set_ylabel("Density")
        st.pyplot(fig)
        plt.close(fig)
    with h_col2:
        skew = float(df[h_var].skew())
        shape = "strongly right-skewed" if skew > 1 else "left-skewed" if skew < -1 else "roughly symmetric or mildly skewed"
        hm = class_median(h_var)
        st.info(
            f"**{h_var}** is {shape} (skewness = {skew:.2f}). The median is "
            f"{hm.get(0, np.nan):,.2f} for no-risk orders and {hm.get(1, np.nan):,.2f} for "
            "late-risk orders. Density curves that lie on top of each other mean the variable "
            "is a weak discriminator; visible shifts or different peaks mean the classes behave "
            "differently on this variable. Skewed variables are not a problem for Random Forest."
        )

    # ---- 3. Box plot ----
    st.subheader("3. Box Plot")
    b_col1, b_col2 = st.columns([2, 1])
    with b_col1:
        b_var = st.selectbox(
            "Variable", PLOT_NUMERIC, index=PLOT_NUMERIC.index("Benefit per order"), key="box_var"
        )
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.boxplot(
            data=visual_df, x="Delivery Risk", y=b_var, hue="Delivery Risk",
            order=order, palette=CLASS_COLORS, legend=False, ax=ax,
        )
        ax.set_title(f"{b_var} by Delivery Risk")
        ax.set_xlabel("Delivery Risk")
        ax.set_ylabel(b_var)
        st.pyplot(fig)
        plt.close(fig)
    with b_col2:
        grp = df.groupby(TARGET)[b_var]
        q1, q3 = grp.quantile(0.25), grp.quantile(0.75)
        med = grp.median()
        out_share = float(
            ((df[b_var] < df[b_var].quantile(0.25) - 1.5 * (df[b_var].quantile(0.75) - df[b_var].quantile(0.25)))
             | (df[b_var] > df[b_var].quantile(0.75) + 1.5 * (df[b_var].quantile(0.75) - df[b_var].quantile(0.25)))).mean()
        )
        st.info(
            f"The boxes show the middle 50% of **{b_var}** for each class. Median (no risk / late "
            f"risk): {med.get(0, np.nan):,.2f} / {med.get(1, np.nan):,.2f}; interquartile range: "
            f"{(q3.get(0, np.nan) - q1.get(0, np.nan)):,.2f} / {(q3.get(1, np.nan) - q1.get(1, np.nan)):,.2f}. "
            f"About {out_share:.1%} of all values lie outside the 1.5xIQR whiskers (outliers). "
            "Boxes at the same height with the same spread mean that the classes are not "
            "separable with this variable alone."
        )

    # ---- 4. Bar chart: late rate by category ----
    st.subheader("4. Late-Delivery Rate by Category (bar chart)")
    r_col1, r_col2 = st.columns([2, 1])
    with r_col1:
        c_var = st.selectbox(
            "Categorical variable", CATEGORICAL_FEATURES,
            index=CATEGORICAL_FEATURES.index("Shipping Mode"), key="bar_var",
        )
        stats = df.groupby(c_var)[TARGET].agg(["mean", "count"]).reset_index()
        if len(stats) > 15:
            stats = stats.nlargest(15, "count")
        stats = stats.sort_values("mean", ascending=False)
        overall = df[TARGET].mean()
        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.4 * len(stats) + 1.5)))
        ax.barh(stats[c_var].astype(str), stats["mean"], color="#4C72B0")
        ax.axvline(overall, color="#D9534F", linestyle="--", label=f"Overall rate ({overall:.1%})")
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(f"Share of late-risk orders by {c_var}")
        ax.set_xlabel("Late-delivery rate")
        ax.set_ylabel(c_var)
        ax.legend(loc="lower right")
        st.pyplot(fig)
        plt.close(fig)
    with r_col2:
        top_row, low_row = stats.iloc[0], stats.iloc[-1]
        st.info(
            f"For **{c_var}**, the late rate ranges from {low_row['mean']:.1%} "
            f"({low_row[c_var]}) to {top_row['mean']:.1%} ({top_row[c_var]}), compared with "
            f"{overall:.1%} overall"
            + (" (the 15 most frequent categories are shown)." if df[c_var].nunique() > 15 else ".")
            + " A large spread means that the variable carries real information about the "
            "target. Shipping Mode is usually the strongest example: faster, more expensive "
            "modes have tighter promised windows and are therefore late more often."
        )


# ===================================================
# TAB 3 - DATA PRE-PROCESSING
# ===================================================

with tab3:
    st.header("Data Pre-processing & Leakage Prevention")
    st.caption(
        "Imputation and one-hot encoding are part of the model Pipeline and are fitted on the "
        "training set only. The outlier and binning demonstrations below also compute their "
        "thresholds from the training set; they explain the data but are not fed to the model."
    )

    # ---- 1. Missing values ----
    st.subheader("1. Missing Values & Imputation")
    all_cols = [TARGET] + SELECTED_FEATURES
    missing_table = pd.DataFrame({
        "Column": all_cols,
        "Missing Values": [int(df[c].isna().sum()) for c in all_cols],
        "Missing (%)": [float(df[c].isna().mean() * 100) for c in all_cols],
    }).sort_values("Missing Values", ascending=False)
    total_missing = int(missing_table["Missing Values"].sum())

    if total_missing == 0:
        st.success(
            "**This dataset has no missing values** (0 missing cells in all columns), so "
            "imputation does not change the data. The Pipeline still contains "
            "`SimpleImputer` (median for numeric, most-frequent for categorical, fitted on the "
            "training set) as a safeguard, so the app also works if a value is missing."
        )
    else:
        st.warning(f"{total_missing:,} missing cells were found; they are imputed inside the Pipeline.")
    st.dataframe(
        missing_table.head(8), hide_index=True,
        column_config={"Missing (%)": st.column_config.NumberColumn(format="%.2f%%")},
    )

    # ---- 2. Encoding ----
    st.subheader("2. Categorical Encoding - One-Hot (Before vs. After)")
    prep = model.named_steps["preprocessor"]  # fitted on X_train inside the model Pipeline
    sample_rows = X_train.head(5)
    encoded = prep.transform(sample_rows)
    encoded = encoded.toarray() if hasattr(encoded, "toarray") else np.asarray(encoded)
    encoded_names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    encoded_frame = pd.DataFrame(encoded, columns=encoded_names)
    shown_cols = [c for c in encoded_frame.columns if c.startswith("Shipping Mode_")]

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Before** (raw values)")
        st.dataframe(sample_rows[["Shipping Mode", "Market", "Type"]].reset_index(drop=True), hide_index=True)
    with e2:
        st.markdown("**After** (one-hot columns for `Shipping Mode`)")
        st.dataframe(encoded_frame[shown_cols], hide_index=True)

    cat_unique = pd.DataFrame({
        "Categorical Feature": CATEGORICAL_FEATURES,
        "Unique Categories": [int(X_train[c].nunique()) for c in CATEGORICAL_FEATURES],
    })
    st.dataframe(cat_unique, hide_index=True)
    st.caption(
        f"{len(SELECTED_FEATURES)} raw predictors become {len(encoded_names)} model columns "
        "after encoding. Random Forest cannot use text, so categories must be converted to "
        "numbers; one-hot encoding avoids inventing an order between categories. The encoder "
        "learns the category list from the training set and uses `handle_unknown='ignore'` for "
        "categories it has not seen."
    )

    # ---- 3. Outliers (IQR) ----
    st.subheader("3. Outlier Detection - IQR Rule (thresholds from the training set)")
    outlier_cols = ["Sales", "Benefit per order", "Product Price", "Order Item Discount"]
    rows = []
    thresholds = {}
    for col in outlier_cols:
        q1, q3 = X_train[col].quantile(0.25), X_train[col].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        thresholds[col] = (lo, hi)
        n_out = int(((X_train[col] < lo) | (X_train[col] > hi)).sum())
        rows.append({
            "Variable": col, "Q1": q1, "Q3": q3, "Lower Bound": lo, "Upper Bound": hi,
            "Outliers (train)": n_out, "Outliers (%)": n_out / len(X_train) * 100,
        })
    st.dataframe(
        pd.DataFrame(rows), hide_index=True,
        column_config={"Outliers (%)": st.column_config.NumberColumn(format="%.2f%%")},
    )

    o_var = st.selectbox("Show before/after for", outlier_cols, index=1, key="out_var")
    lo, hi = thresholds[o_var]
    clipped = X_train[o_var].clip(lower=lo, upper=hi)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    sns.boxplot(y=X_train[o_var], ax=axes[0], color="#9ecae1")
    axes[0].set_title(f"Before: {o_var}")
    sns.boxplot(y=clipped, ax=axes[1], color="#a1d99b")
    axes[1].set_title("After: clipped to the IQR bounds")
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(pd.DataFrame({"Before": X_train[o_var].describe(), "After (clipped)": clipped.describe()}).T)
    st.caption(
        "Decision: outliers are **detected but not removed or clipped** for the model. The "
        "extreme values are real, valid orders (large purchases, loss-making orders), and "
        "Random Forest splits on thresholds, so it is not distorted by extreme values. "
        "Clipping would only discard information."
    )

    # ---- 4. Discretization ----
    st.subheader("4. Discretization - Quantile Binning of Sales (edges from the training set)")
    edges = np.unique(X_train["Sales"].quantile([0, 0.25, 0.5, 0.75, 1.0]).values)
    edges[0], edges[-1] = -np.inf, np.inf
    bin_labels = [f"Q{i + 1}" for i in range(len(edges) - 1)]
    sales_bins = pd.cut(df["Sales"], bins=edges, labels=bin_labels)
    bin_table = (
        pd.DataFrame({"Sales Bin": sales_bins, TARGET: df[TARGET]})
        .groupby("Sales Bin", observed=True)[TARGET]
        .agg(Orders="count", Late_Rate="mean")
        .reset_index()
    )
    bin_table["Late_Rate"] = bin_table["Late_Rate"] * 100
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Before:** continuous `Sales`")
        st.dataframe(df["Sales"].describe().to_frame().T)
        st.markdown("**After:** 4 equal-frequency bins")
        st.dataframe(
            bin_table, hide_index=True,
            column_config={"Late_Rate": st.column_config.NumberColumn("Late rate (%)", format="%.1f%%")},
        )
    with d2:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.bar(bin_table["Sales Bin"].astype(str), bin_table["Late_Rate"], color="#4C72B0")
        ax.axhline(df[TARGET].mean() * 100, color="#D9534F", linestyle="--", label="Overall rate")
        ax.set_title("Late rate by Sales quartile")
        ax.set_xlabel("Sales bin (Q1 = lowest)")
        ax.set_ylabel("Late-delivery rate (%)")
        ax.set_ylim(0, 100)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    spread = bin_table["Late_Rate"].max() - bin_table["Late_Rate"].min()
    st.caption(
        f"The late rate differs by only {spread:.1f} percentage points between the lowest and "
        "highest Sales quartile, which confirms that order value is a weak predictor. "
        "Binning is shown to explore the variable; the model keeps the exact values because "
        "trees find their own split points."
    )

    # ---- 5. Correlation ----
    st.subheader("5. Correlation Analysis & Heatmap")
    corr_matrix = df[NUMERIC_FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(
        corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
        linewidths=0.5, annot_kws={"size": 7}, ax=ax,
    )
    ax.set_title("Correlation Matrix (Numeric Predictors & Target)")
    st.pyplot(fig)
    plt.close(fig)

    pred_corr = corr_matrix.loc[NUMERIC_FEATURES, NUMERIC_FEATURES]
    pairs = (
        pred_corr.where(np.triu(np.ones(pred_corr.shape, dtype=bool), k=1))
        .stack().rename("r").reset_index()
    )
    pairs.columns = ["Variable A", "Variable B", "r"]
    strong = pairs[pairs["r"].abs() >= 0.80].sort_values("r", key=abs, ascending=False)
    target_corr = corr_matrix[TARGET].drop(TARGET).abs().sort_values(ascending=False)
    strong_text = (
        "; ".join(f"{a} & {b} (r = {r:.2f})" for a, b, r in strong.head(5).itertuples(index=False))
        if len(strong) else "none"
    )
    st.info(
        f"**Redundant pairs (|r| >= 0.80):** {strong_text}. These variables are almost "
        "arithmetic functions of each other (Sales = Product Price x Quantity, and Sales per "
        "customer = Sales - Discount), so they carry mostly the same information. Random "
        "Forest tolerates this, but it splits importance between them. "
        f"**Correlation with the target** is weak for every numeric variable (strongest: "
        f"{target_corr.index[0]}, |r| = {target_corr.iloc[0]:.2f}), which means no single "
        "numeric variable explains late delivery."
    )

    # ---- 6. Scale check ----
    st.subheader("6. Scale Check")
    scale_df = (
        df[NUMERIC_FEATURES].agg(["min", "max", "mean", "std"]).T
        .reset_index().rename(columns={"index": "Feature"})
    )
    st.dataframe(scale_df, hide_index=True)
    st.info(
        "**Scale check decision:** the numeric ranges differ greatly (e.g. `Order Item "
        "Discount Rate` is between 0 and 1, while `Sales` and `Benefit per order` reach "
        "hundreds or thousands). Normalization / standardization is **not applied** because "
        "the chosen model, Random Forest, splits nodes on thresholds of single features and is "
        "not sensitive to scale. It would be required for a distance-based model such as kNN."
    )


# ===================================================
# TAB 4 - FEATURE IMPORTANCE (FITTED ON THE TRAINING SET ONLY)
# ===================================================

with tab4:
    st.header("Feature Importance (Training Set)")
    st.markdown(
        "Two techniques are used and compared. **Random Forest importance** "
        "(`feature_importances_`, impurity-based) works with the mixed numeric/categorical data "
        "after one-hot encoding; I sum the one-hot columns back to the original variable. "
        "It is known to favour variables with many distinct values, so I cross-check it with "
        "**permutation importance** (drop in accuracy when one variable is shuffled), computed "
        "on a 3,000-row subsample of the **training** set. Neither technique uses the test set."
    )

    ranking = rf_df.copy()
    ranking["RF Rank"] = np.arange(1, len(ranking) + 1)
    perm_rank = perm_df.copy()
    perm_rank["Permutation Rank"] = np.arange(1, len(perm_rank) + 1)
    comparison = ranking.merge(perm_rank, on="Feature").sort_values("RF Rank")

    t1, t2 = st.columns(2)
    with t1:
        st.subheader("Random Forest importance")
        st.dataframe(
            rf_df.assign(Rank=np.arange(1, len(rf_df) + 1))[["Rank", "Feature", "RF Importance"]],
            hide_index=True,
            column_config={"RF Importance": st.column_config.NumberColumn(format="%.4f")},
        )
    with t2:
        st.subheader("Permutation importance")
        st.dataframe(
            perm_df.assign(Rank=np.arange(1, len(perm_df) + 1))[
                ["Rank", "Feature", "Permutation Importance", "Std"]
            ],
            hide_index=True,
            column_config={
                "Permutation Importance": st.column_config.NumberColumn(format="%.4f"),
                "Std": st.column_config.NumberColumn(format="%.4f"),
            },
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    sns.barplot(
        data=rf_df, x="RF Importance", y="Feature", hue="Feature",
        palette="viridis", legend=False, ax=axes[0],
    )
    axes[0].set_title("Random Forest importance (aggregated, training set)")
    sns.barplot(
        data=perm_df, x="Permutation Importance", y="Feature", hue="Feature",
        palette="magma", legend=False, ax=axes[1],
    )
    axes[1].set_title("Permutation importance (training subsample)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    rf_top3 = rf_df.head(3)["Feature"].tolist()
    perm_top3 = perm_df.head(3)["Feature"].tolist()
    overlap = sorted(set(rf_top3) & set(perm_top3))
    rf_bottom3 = rf_df.tail(3)["Feature"].tolist()
    shipping_rank = int(rf_df.index[rf_df["Feature"] == "Shipping Mode"][0]) + 1

    st.subheader("Interpretation")
    st.markdown(
        f"""
        * **Most important (Random Forest):** {", ".join(rf_top3)}. **Most important (permutation):** {", ".join(perm_top3)}.
        * **Agreement:** {"both techniques share " + ", ".join(overlap) + " in their top 3" if overlap else "the two top-3 lists differ - impurity importance favours variables with many values, permutation importance measures the real effect on accuracy"}.
        * **Least important:** {", ".join(rf_bottom3)}.
        * `Shipping Mode` is ranked #{shipping_rank} by Random Forest importance. This matches the bar chart in Tab 2, where the late rate differs strongly between shipping modes, while the histogram and box plots showed that financial variables barely separate the classes.
        * High-cardinality variables such as `Order Country` or `Category Name` can look more important in the impurity ranking than they really are; the permutation ranking is the more reliable check for them.
        """
    )

    with st.expander("Top 20 encoded (one-hot) features"):
        st.dataframe(encoded_df.head(20), hide_index=True)


# ===================================================
# TAB 5 - CLASSIFICATION MODEL
# ===================================================

with tab5:
    st.header("Classification Model Evaluation")

    main_col, side_col = st.columns([2, 1])

    with main_col:
        params_text = ", ".join(f"`{k}={v}`" for k, v in best_params.items())
        st.markdown(
            f"""
            **Model:** `RandomForestClassifier` ({params_text}, `class_weight='balanced'`,
            `random_state={RANDOM_STATE}`) inside a scikit-learn `Pipeline`
            (`SimpleImputer` -> `OneHotEncoder` -> classifier) with an 80/20 stratified split
            (`random_state={RANDOM_STATE}`).

            **Why Random Forest instead of kNN?** The data mixes 8 categorical and 13 numeric
            variables of very different scales. Random Forest handles this without scaling,
            captures interactions (e.g. shipping mode x order date), is robust to outliers and
            provides feature importances. kNN would need scaling and would suffer from the
            ~150 one-hot columns.

            **No data leakage:** the imputers, the encoder and the forest are fitted on the
            training set only; the test set and the user input in Tab 6 pass through the same
            fitted Pipeline.
            """
        )

        if tuning_info is not None:
            st.markdown(
                f"**Hyper-parameter tuning:** `RandomizedSearchCV` with "
                f"{tuning_info['cv_folds']}-fold stratified cross-validation "
                f"({tuning_info['n_iter']} candidates) on the **training set only** "
                f"(`tune_model.py`). Best mean CV accuracy: **{tuning_info['cv_mean_accuracy']:.2%}**."
            )
            try:
                with st.expander("Cross-validation results"):
                    st.dataframe(pd.read_csv(CV_RESULTS_PATH), hide_index=True)
            except FileNotFoundError:
                pass
        else:
            st.caption("Default hyper-parameters are used (`data/best_params.json` not found).")

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Risk (0)", "Late Risk (1)"],
            yticklabels=["No Risk (0)", "Late Risk (1)"], ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix (Test Set)")
        st.pyplot(fig)
        plt.close(fig)

        report_dict = classification_report(
            y_test, y_pred, labels=[0, 1],
            target_names=["No Late-Delivery Risk", "Late-Delivery Risk"],
            output_dict=True, zero_division=0,
        )
        st.dataframe(pd.DataFrame(report_dict).T)

    with side_col:
        st.subheader("Test-Set Performance")
        st.metric("Accuracy", f"{accuracy:.2%}")
        st.metric("Error Rate (1 - Accuracy)", f"{error_rate:.2%}")
        st.metric("Train Rows", f"{len(X_train):,}")
        st.metric("Test Rows", f"{len(X_test):,}")

    st.subheader("How good is this accuracy?")
    comp_df = pd.DataFrame({
        "Model": [
            "Always predict the majority class",
            "Rule: majority class per Shipping Mode",
            f"Random Forest, top-{TOP_K} features",
            "Random Forest, all features (final model)",
        ],
        "Test Accuracy": [baseline_accuracy, rule_accuracy, topk_accuracy, accuracy],
    })
    comp_df["Test Accuracy"] = comp_df["Test Accuracy"] * 100
    st.dataframe(
        comp_df, hide_index=True,
        column_config={"Test Accuracy": st.column_config.NumberColumn(format="%.2f%%")},
    )
    st.markdown(
        f"""
        * The top-{TOP_K} features (ranked on the training set: {", ".join(top_features)}) give
          {topk_accuracy:.2%} versus {accuracy:.2%} with all features, so
          {"the smaller feature set is almost as good and much simpler" if accuracy - topk_accuracy < 0.01 else "the remaining features still add useful information"}.
        * **Why is the accuracy not higher?** The target is created by comparing the *real*
          shipping days with the *scheduled* days. The real days are only known after delivery,
          so they cannot be used for a prediction made when the order is placed. Columns such
          as `Days for shipping (real)`, `Delivery Status` or `Order Status` would push the
          accuracy close to 100%, but that would be data leakage, not a useful model. With only
          order-time information, a large part of the lateness is simply not predictable, so
          roughly 70-75% is a realistic ceiling here.
        * The model's gain over the simple shipping-mode rule comes mainly from the order-date
          features (`Order Hour` is the strongest one in the importance ranking in Tab 4).
          The accuracy reported here is the one actually obtained on the untouched test set.
        """
    )


# ===================================================
# TAB 6 - PREDICTION INTERFACE
# ===================================================

with tab6:
    st.header("Make a Prediction")
    st.caption(
        "Enter the details of a new order. Values that depend on each other (sales, discount, "
        "scheduled days) are calculated for you, so the input is always consistent."
    )

    pred_col, perf_col = st.columns([2.5, 1])

    with perf_col:
        st.subheader("Model Reliability")
        st.metric("Test Accuracy", f"{accuracy:.2%}")
        st.metric("Test Error Rate", f"{error_rate:.2%}")
        st.caption(
            f"A model that always guesses the majority class gets {baseline_accuracy:.2%}. "
            "Treat the probability as a risk score, not a certainty."
        )

    with pred_col:
        st.subheader("Shipping, Region & Product (updates live)")
        d1, d2 = st.columns(2)

        with d1:
            selected_market = st.selectbox("Market", sorted(df["Market"].unique().tolist()))
            market_df = df[df["Market"] == selected_market]
            selected_region = st.selectbox("Order Region", sorted(market_df["Order Region"].unique().tolist()))
            region_df = market_df[market_df["Order Region"] == selected_region]
            selected_country = st.selectbox("Order Country", sorted(region_df["Order Country"].unique().tolist()))

        with d2:
            shipping_mode = st.selectbox("Shipping Mode", sorted(df["Shipping Mode"].unique().tolist()))
            sched_days = int(
                df.loc[df["Shipping Mode"] == shipping_mode, "Days for shipment (scheduled)"].mode().iloc[0]
            )
            st.number_input(
                "Days for shipment (scheduled) - set by the shipping mode",
                min_value=sched_days, max_value=sched_days, value=sched_days, disabled=True,
            )
            selected_department = st.selectbox("Department Name", sorted(df["Department Name"].unique().tolist()))
            dept_df = df[df["Department Name"] == selected_department]
            selected_category = st.selectbox("Category Name", sorted(dept_df["Category Name"].unique().tolist()))

        with st.form("prediction_form"):
            f1, f2 = st.columns(2)
            with f1:
                payment_type = st.selectbox("Payment Type", sorted(df["Type"].unique().tolist()))
                segment = st.selectbox("Customer Segment", sorted(df["Customer Segment"].unique().tolist()))
                product_price = st.number_input(
                    "Product Price",
                    min_value=0.0, max_value=float(df["Product Price"].max()),
                    value=float(df["Product Price"].median()), step=1.0, format="%.2f",
                )
                qty_opts = sorted(df["Order Item Quantity"].astype(int).unique().tolist())
                quantity = st.select_slider("Order Item Quantity", options=qty_opts, value=qty_opts[0])
            with f2:
                discount_rate = st.slider(
                    "Order Item Discount Rate",
                    min_value=float(df["Order Item Discount Rate"].min()),
                    max_value=float(df["Order Item Discount Rate"].max()),
                    value=float(df["Order Item Discount Rate"].median()), step=0.01, format="%.2f",
                )
                benefit = st.number_input(
                    "Benefit per order",
                    min_value=float(df["Benefit per order"].min()),
                    max_value=float(df["Benefit per order"].max()),
                    value=float(df["Benefit per order"].median()), step=1.0, format="%.2f",
                )
                min_year, max_year = int(df["Order Year"].min()), int(df["Order Year"].max())
                default_date = datetime.date(max_year, 6, 15)
                order_date = st.date_input(
                    "Order date",
                    value=default_date,
                    min_value=datetime.date(min_year, 1, 1),
                    max_value=datetime.date(max_year, 12, 31),
                )
                order_hour = st.slider("Order hour (0-23)", 0, 23, 12)

            submitted = st.form_submit_button("Predict Late-Delivery Risk", type="primary")

        if submitted:
            # Derived variables (same relationships as in the dataset).
            sales = round(product_price * quantity, 2)
            discount = round(sales * discount_rate, 2)
            sales_per_customer = round(sales - discount, 2)

            user_input = {
                "Type": payment_type,
                "Category Name": selected_category,
                "Department Name": selected_department,
                "Customer Segment": segment,
                "Market": selected_market,
                "Order Region": selected_region,
                "Order Country": selected_country,
                "Shipping Mode": shipping_mode,
                "Days for shipment (scheduled)": sched_days,
                "Benefit per order": benefit,
                "Sales per customer": sales_per_customer,
                "Order Item Discount": discount,
                "Order Item Discount Rate": discount_rate,
                "Order Item Quantity": quantity,
                "Product Price": product_price,
                "Sales": sales,
                "Order Year": order_date.year,
                "Order Month": order_date.month,
                "Order Day": order_date.day,
                "Order Weekday": order_date.weekday(),
                "Order Hour": order_hour,
            }
            input_df = pd.DataFrame([user_input], columns=SELECTED_FEATURES)

            # The same fitted Pipeline (imputer + encoder + forest) used for the test set.
            pred_class = int(model.predict(input_df)[0])
            probs = model.predict_proba(input_df)[0]
            class_probs = dict(zip(model.named_steps["classifier"].classes_, probs))

            if pred_class == 1:
                st.error("⚠️ High risk of late delivery (class 1)")
            else:
                st.success("✅ Low risk of late delivery (class 0)")

            p_col1, p_col2, p_col3 = st.columns(3)
            p_col1.metric("No-risk probability (0)", f"{class_probs.get(0, 0.0):.2%}")
            p_col2.metric("Late-risk probability (1)", f"{class_probs.get(1, 0.0):.2%}")
            p_col3.metric("Model test accuracy", f"{accuracy:.2%}")
            st.progress(float(class_probs.get(1, 0.0)), text="Late-delivery risk score")

            with st.expander("Values sent to the model"):
                st.dataframe(input_df.T.rename(columns={0: "Value"}).astype(str))
