# Credit Card Fraud Detection

A machine learning pipeline and interactive dashboard that classifies credit card transactions as **genuine** or **fraudulent**
**Live dashboard:** https://ad1tya0478-credit-card-fraud-detection-anal-dashboardapp-3umw5a.streamlit.app/
**Dataset files (Hugging Face):** https://huggingface.co/datasets/aditya0810/credit_card

## Overview

Fraud is rare: only **0.17%** of transactions in this dataset are fraudulent, so a model that always predicts "genuine" is 99.8% accurate and catches nothing. This project is built around that problem. It uses metrics that focus on the fraud class (precision, recall, F1, PR-AUC), handles the imbalance correctly, and keeps the test set untouched until the final evaluation.

The project has two parts:

1. **Five Jupyter notebooks** that clean the data, explore it, preprocess it, train nine candidate models and evaluate them.
2. **A Streamlit dashboard** that presents the data, lets you score a transaction with any trained model, and shows the model performance in detail.

## Results

Final model: **Random Forest + SMOTE**, chosen by cross-validated PR-AUC on the training set *before* the test set was scored.

| Metric (test set: 56,746 transactions, 95 fraud) | Value |
|---|---|
| PR-AUC | 0.806 (95% CI 0.716 to 0.888) |
| ROC-AUC | 0.954 |

Performance at three decision thresholds:

| Threshold | Precision | Recall | F1 | Fraud caught | False alarms | Fraud missed |
|---|---|---|---|---|---|---|
| 0.50 (default) | 0.911 | 0.758 | 0.828 | 72 | 7 | 23 |
| 0.61 (F1-tuned) | 0.972 | 0.737 | 0.838 | 70 | 2 | 25 |
| 0.05 (90% recall target) | 0.126 | 0.874 | 0.220 | 83 | 577 | 12 |

The right threshold depends on the cost of a missed fraud against the cost of a false alarm. The 0.05 threshold is saved as the project's default in `models/thresholds.json`.

Best strategy for each model type, compared on the test set:

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| Random Forest (SMOTE) | 0.842 | 0.806 | 0.954 |
| Decision Tree (baseline) | 0.752 | 0.724 | 0.877 |
| Logistic Regression (SMOTE) | 0.756 | 0.689 | 0.966 |

> With only 95 fraud cases in the test set, the confidence intervals are wide and overlap. Small differences between models should be treated as noise. Logistic Regression has the highest ROC-AUC but the lowest PR-AUC, which shows why ROC-AUC is misleading on imbalanced data.

## Dashboard

The Streamlit app has four pages. It uses a dark theme.

| Page | File | What it does |
|---|---|---|
| **Home** | `app.py` | Summary cards (transactions after deduplication, genuine, fraudulent, fraud rate), class distribution chart, transactions by hour offset (log scale), and a summary of the final model (precision, recall, PR-AUC, ROC-AUC, and how many frauds it caught on the test set) |
| **Fraud Prediction** | `pages/Fraud_Detection.py` | Choose any of the 9 trained models, load a random real genuine or fraud transaction from the test set (or enter your own amount, day, hour and V1 to V28 values), adjust the decision threshold, and get a fraud-probability gauge with a flagged or genuine verdict |
| **Transaction Explorer** | `pages/transaction_Explorer.py` | Filter the cleaned dataset by class, amount range and hour offset, view the matching rows, see an Amount histogram by class, and download the filtered data as CSV |
| **Visual Insights** | `pages/Visual_Insights.py` | Cross-validation comparison of all 9 models, test-set PR-AUC with bootstrap error bars and ROC-AUC, precision-recall and ROC curves, and an interactive confusion matrix with a threshold slider |

`utils.py` holds the shared code: file paths, cached data and model loaders, the dark theme, and clear error messages that name the notebook to run if a file is missing.

> **About the hour:** `Time` in this dataset is seconds since the first transaction, not clock time. The dashboard's "hour" is a relative offset within the two-day window.

## Where the Data Lives

The CSV files are too large to commit to GitHub, so they are hosted in a public Hugging Face dataset repository: [`aditya0810/credit_card`](https://huggingface.co/datasets/aditya0810/credit_card).

- The dashboard downloads `creditcard_cleaned.csv`, `X_test.csv` and `y_test.csv` from there at run time, using `huggingface_hub`.
- Trained models and result tables are small and are committed to this repository (`models/` and `results/`).
- `upload_to_hf.py` uploads every CSV in `Data/` to the Hugging Face repo. Run it again after re-running the notebooks, so the dashboard uses the latest data.

If your Hugging Face repository is private, provide a token (the `HF_TOKEN` environment variable, or a Streamlit secret) so the downloads work.

## Pipeline

Five notebooks run in order. Each reads the files saved by the one before it.

| # | Notebook | What it does | Saves |
|---|---|---|---|
| 1 | `data-cleaning.ipynb` | Validates the data, removes 1,081 duplicate rows (284,807 to 283,726) | `Data/creditcard_cleaned.csv` |
| 2 | `eda.ipynb` | Class imbalance, Amount, correlations, strongest features, time pattern | (plots only) |
| 3 | `preProcessing.ipynb` | Stratified 80/20 split, then scales Amount (RobustScaler) and Time (StandardScaler), fitted on the training set only | `X_train`, `y_train`, `X_test`, `y_test` CSVs; `models/amount_scaler.pkl`, `models/time_scaler.pkl` |
| 4 | `model_training.ipynb` | Trains 3 models x 3 strategies (baseline, class weights, SMOTE) and compares them with stratified 5-fold cross-validation | 9 models, `models/feature_columns.pkl`, `results/cv_results.csv` |
| 5 | `evaluation.ipynb` | Declares the final model, tunes thresholds on training data, scores the test set once with bootstrap confidence intervals | `models/final_model.pkl`, `models/thresholds.json`, tables and plots in `results/` |

### Design decisions

- **Split before scaling:** scalers learn only from training rows, so the test set stays unseen.
- **SMOTE inside the CV pipeline:** synthetic fraud rows are created only from each fold's training part (ratio 0.1, not 1:1).
- **PR-AUC for model selection:** it focuses on the fraud class and is not inflated by the many genuine transactions.
- **Final model declared before test scoring:** the test set is used to report, never to choose.
- **Thresholds from training data:** chosen from out-of-fold predictions, then applied once to the test set.
- **Bootstrap confidence intervals:** 1,000 resamples show how uncertain the test numbers are.

## Dataset

The [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from the ULB Machine Learning Group: transactions by European cardholders over two days.

- 284,807 transactions, 31 columns (`Time`, `V1` to `V28`, `Amount`, `Class`)
- `V1` to `V28` are PCA-transformed, so their meaning is not public
- `Time` is seconds since the first transaction (a relative offset, not clock time)
- `Class`: 1 = fraud, 0 = genuine

The raw file is not included in this repository. Download `creditcard.csv` from Kaggle and place it at `Data/creditcard.csv` to re-run the notebooks.

## Project Structure

```
.
├── NoteBooks/
│   ├── data-cleaning.ipynb
│   ├── eda.ipynb
│   ├── preProcessing.ipynb
│   ├── model_training.ipynb
│   └── evaluation.ipynb
├── dashboard/
│   ├── app.py                      # Home page
│   ├── utils.py                    # Shared loaders, theme, helpers
│   └── pages/
│       ├── Fraud_Detection.py
│       ├── transaction_Explorer.py
│       └── Visual_Insights.py
├── Data/                           # Generated CSVs (hosted on Hugging Face, not committed)
├── models/                         # Trained models, scalers, thresholds
├── results/                        # CV results, metrics tables, plots
├── upload_to_hf.py                 # Uploads Data/*.csv to Hugging Face
├── requirements.txt
└── README.md
```

## Getting Started

**1. Clone and install**

```bash
git clone <https://github.com/ad1tya0478/Credit_Card_Fraud_Detection_Analyzer>
cd <repository-folder>
pip install -r requirements.txt
```

**2. Run only the dashboard**

The repository already contains the trained models and results, and the dashboard fetches the CSVs from Hugging Face, so you only need an internet connection:

```bash
streamlit run dashboard/app.py
```

**3. Or re-run the whole pipeline**

Download `creditcard.csv` from Kaggle into `Data/`, then open each notebook inside `NoteBooks/` and use *Restart Kernel and Run All*:

1. `data-cleaning.ipynb`
2. `eda.ipynb` (can run any time after step 1)
3. `preProcessing.ipynb`
4. `model_training.ipynb` (the slowest, about 10 to 30 minutes)
5. `evaluation.ipynb`

Run them from inside `NoteBooks/`, because paths such as `../Data/` are relative. After the run, upload the new CSVs with `python upload_to_hf.py` (requires `huggingface-cli login` or an `HF_TOKEN`).

## Deployment

The dashboard is deployed on Streamlit Community Cloud.

1. Push the repository to GitHub, including `models/` and `results/` (the dashboard reads them from disk).
2. Create a new app on Streamlit Community Cloud and set the main file path to `dashboard/app.py`.
3. Make sure `requirements.txt` includes every library the app imports (see Tech Stack).
4. The CSV files are fetched from the Hugging Face dataset repository at run time.

## Using the Saved Model

To score a new transaction in your own code:

1. Scale `Amount` with `amount_scaler.pkl` and `Time` with `time_scaler.pkl`
2. Order the columns exactly as in `feature_columns.pkl`
3. Load `final_model.pkl` and call `predict_proba`
4. Compare the fraud probability with the threshold in `thresholds.json`

The SMOTE models are `imbalanced-learn` pipelines, so `imbalanced-learn` must be installed wherever they are loaded.

## Limitations

- The features are anonymised, so results cannot be explained in business terms
- Only two days of data; fraud patterns change over time
- Only 473 fraud cases in total (95 in the test set), so metrics are noisy
- Thresholds are tuned on models trained on 80% of the training data and applied to a model trained on 100%, so they transfer approximately
- No extensive hyper-parameter tuning, and one train-test split
- A prototype, not a production fraud system: it scores single transactions on request and does not process a live stream

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, imbalanced-learn, Matplotlib, Seaborn, Plotly, Streamlit, Joblib, Hugging Face Hub, Jupyter.

## Author

**Aditya Sharma**

## Acknowledgements

Dataset: Dal Pozzolo, A. et al. (2015), *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE SSCI. Provided by the ULB Machine Learning Group.
