# Late Delivery Risk Prediction in Supply Chains (LDRP)

* **Student Name & Surname:** Rumeysa Aydın
* **Student Number:** 0515240007
* **Live App Link:** https://ldrprediction.streamlit.app/
* **GitHub Repository:** https://github.com/rumeysa478/LDRP

## Problem

Late deliveries raise logistics costs, damage customer trust and disrupt inventory planning in e-commerce.
This app predicts, **at the moment an order is placed**, whether the order is at risk of being delivered late
(`Late_delivery_risk`: 0 = no risk, 1 = late risk). Logistics and operations teams can use the risk score to
prioritise shipments or change the shipping mode before the order leaves the warehouse.

## Dataset

* **Name:** DataCo Smart Supply Chain for Big Data Analysis
* **Source:** https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis
* **Creators:** Constante, F., Silva, F., Pereira, A. (2019), originally published on Mendeley Data. Please check the license on the Kaggle page.
* **Row:** one order line item. **Target:** `Late_delivery_risk`. **Predictors:** 8 categorical + 13 numeric variables (5 of them derived from the order date).
* **Sample:** 60,000 random rows (`random_state=42`) of the ~180,000 original rows, created by `prepare_dataset.py`.
* **Excluded to prevent leakage:** `Days for shipping (real)`, `Delivery Status`, `shipping date` (they reveal the outcome) and `Order Status` (cancelled / suspected-fraud orders always have risk 0).

## Features of the App

* **1. Data Overview:** dataset description, preview, shape, dtypes, summary statistics, class distribution.
* **2. Visualization:** scatter plot, histogram, box plot and a late-rate bar chart with user-selectable variables and explanations computed from the data.
* **3. Preprocessing:** missing-value check and imputation, one-hot encoding (before/after), IQR outlier analysis, quantile binning, correlation heatmap with interpretation and the scale check.
* **4. Feature Importance:** Random Forest importance and permutation importance (both on the training set), sorted tables, bar charts and a comparison.
* **5. Classification Model:** leakage-free Pipeline, tuned Random Forest, accuracy / error rate, confusion matrix, classification report, baselines and a top-k feature comparison.
* **6. Prediction:** form-based input (dependent values are calculated automatically), predicted class and probabilities, with the model accuracy next to the result.

## Results (test set, 20%)

| Model | Accuracy |
|---|---|
| Always predict the majority class | 54.95% |
| Rule: majority class per Shipping Mode | 68.88% |
| **Random Forest (final model)** | **71.60%** (error rate 28.40%) |
| Random Forest, top-8 features | 71.63% |

5-fold cross-validation on the training set (`tune_model.py`) gives a mean accuracy of 71.81%.

**Why not 90%?** The target compares the *real* shipping days with the *scheduled* days. The real days are only known after
delivery, so a model that predicts at order time cannot use them. Using columns such as `Days for shipping (real)` would give
almost 100% accuracy, but that would be data leakage. With order-time information only, about 70-75% is a realistic ceiling.
The reported numbers are the ones actually obtained.

## Project Structure

```text
LDRP/
├── app.py                  # Streamlit app
├── common.py               # shared constants, data loading, Pipeline
├── prepare_dataset.py      # raw CSV -> data/DataCoSupplyChain_clean.csv
├── tune_model.py           # RandomizedSearchCV (training set only) -> data/best_params.json
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    ├── DataCoSupplyChain_clean.csv
    ├── best_params.json
    └── cv_results.csv
```

## How to Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Optional (the generated files are already in `data/`):

```bash
# download DataCoSupplyChainDataset.csv from Kaggle into data/
python prepare_dataset.py     # rebuilds the 60,000-row clean dataset
python tune_model.py          # re-runs the hyper-parameter search (about 10-30 minutes)
```

## References

* Constante, F., Silva, F., Pereira, A. (2019). *DataCo Smart Supply Chain for Big Data Analysis*. Mendeley Data / Kaggle: https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis
* Streamlit documentation: https://docs.streamlit.io
* scikit-learn documentation (Pipeline, ColumnTransformer, RandomForestClassifier, RandomizedSearchCV, permutation_importance): https://scikit-learn.org/stable/
* seaborn and matplotlib documentation: https://seaborn.pydata.org, https://matplotlib.org

## AI Use Statement

I used **Claude (Anthropic)**, **Gemini** as a helper for this project:

* to review my first version of `app.py` against the assignment instructions and to point out problems (a mis-indented prediction tab, missing README sections, data leakage risks);
* to propose and write the improved version of `app.py` and the helper files (`common.py`, `tune_model.py`, the updated `prepare_dataset.py`), including the date features, the removal of `Order Status`, the hyper-parameter search, the permutation-importance comparison and the extra preprocessing demonstrations;
* to draft this README.

How I checked the output: I read and ran the code locally, checked every tab for errors, confirmed that all fitted steps are inside the Pipeline and fitted on the training set only, and verified the accuracy numbers myself. 
