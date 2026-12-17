
# Late Delivery Risk Prediction in Supply Chains (LDRP)

* **Student Name & Surname:** Rumeysa Aydın
* **Student Number:** 0515240007
* **Live App Link:** https://ldrprediction.streamlit.app/
* **GitHub Repository:** https://github.com/rumeysa478/LDRP


## Dataset Description & Source

This project predicts whether a supply-chain order item has a late-delivery risk (`Late_delivery_risk`: `0` = No late-delivery risk, `1` = Late-delivery risk). Each row represents an order line item containing shipping details, order financials, and customer/region attributes.

* **Dataset:** DataCo Smart Supply Chain for Big Data Analysis (20,000-row sample saved as `data/DataCoSupplyChain_clean.csv`)
* **Source Link:** https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis

## Features

* **1. Data Overview:** Dataset dimensions, data types, summary statistics, and target class (`0` / `1`) distribution.
* **2. Visualization:** Scatter plot, histogram, and box plot for sales, benefit per order, and scheduled shipping days with interpretations.
* **3. Preprocessing:** Missing-value analysis, `SimpleImputer` (median / most frequent), `OneHotEncoder(handle_unknown="ignore")`, correlation heatmap, and scale check decision.
* **4. Feature Importance:** Random Forest feature importances (aggregated per feature and top 20 encoded features) computed on the training set.
* **5. Classification Model:** 80/20 stratified train-test split with a leakage-free scikit-learn `Pipeline` and `RandomForestClassifier` (`n_estimators=150`, `max_depth=18`, `class_weight="balanced"`), displaying test accuracy, error rate, confusion matrix, and classification report.
* **6. Prediction:** Interactive input interface using the trained pipeline to predict class and probabilities alongside model accuracy and error rate.

## Project Structure

```text
LDRP/
├── app.py
├── prepare_dataset.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    └── DataCoSupplyChain_clean.csv

```

## How to Run Locally


```bash
pip install -r requirements.txt
python prepare_dataset.py
python -m streamlit run app.py

```

## Kullanılan Kütüphaneler

* `streamlit`, `pandas`, `numpy`
* `matplotlib`, `seaborn`
* `scikit-learn`

## References

* DataCo Smart Supply Chain for Big Data Analysis (Kaggle): https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis
* Streamlit Documentation: https://docs.streamlit.io/
* scikit-learn Documentation: https://scikit-learn.org/stable/

## AI Use Statement

* **Tools Used:** GitHub Copilot and Gemini.
* **Steps Used:** Used as coding and troubleshooting assistants during Streamlit tab layout/UI updates, environment and Git setup debugging, dataset preparation/visualization refinement, and README structuring.
* **How Outputs Were Checked:** All generated code, preprocessing pipelines, evaluation metrics, and explanations were reviewed, run locally, and verified against the project instructions and live app behavior.
  
