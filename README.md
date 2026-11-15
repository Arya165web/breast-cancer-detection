# Breast Cancer Detection System

A machine learning pipeline that classifies breast tumours as
**Malignant** or **Benign** from the Wisconsin Diagnostic Breast Cancer
(WDBC) dataset, with a Streamlit app for real-time prediction.

Built for the Code-a-Nova ML Developer Internship take-home task.

> **Disclaimer:** This system is for educational purposes and not a
> medical diagnosis tool.

  ----------------------------------- -------------------------------------------------------------
  **Repository**                      `<add GitHub URL>`

  **Live demo**                       `<optional: add Streamlit Cloud / Hugging Face Spaces URL>`

  **Demo video**                      `<add Loom / video URL>`

  **Colab**                           `<optional: add Colab link>`
  ----------------------------------- -------------------------------------------------------------

------------------------------------------------------------------------

## Highlights

-   Three models compared: Logistic Regression, Random Forest, XGBoost
-   Hyperparameters tuned with `GridSearchCV` using stratified 5-fold
    cross-validation and ROC-AUC scoring
-   Leakage-free workflow: preprocessing and scaling are inside a
    scikit-learn Pipeline
-   Malignant is treated as the positive class because missing cancer
    cases is the costly error
-   Model selection prioritises malignant recall, then precision, then
    ROC-AUC
-   Streamlit application for real-time prediction with confidence score

------------------------------------------------------------------------

## Dataset

**Wisconsin Diagnostic Breast Cancer (WDBC)** contains 569 samples and
30 numeric features computed from digitised images of fine needle
aspirates (FNA) of breast masses.

Classes: - Benign: 357 samples - Malignant: 212 samples

The dataset is loaded using scikit-learn:

``` python
from sklearn.datasets import load_breast_cancer
```

No external data files are stored in the repository.

------------------------------------------------------------------------

## Project Structure

    breast-cancer-detection/
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    ├── config.py
    ├── notebooks/
    │   └── breast_cancer_detection.ipynb
    ├── src/
    │   ├── data_loader.py
    │   ├── preprocessing.py
    │   ├── models.py
    │   ├── train.py
    │   ├── evaluate.py
    │   └── predict.py
    ├── app/
    │   └── streamlit_app.py
    ├── models/
    │   ├── best_model.joblib
    │   └── metadata.json
    └── reports/
        ├── results.csv
        └── figures/

------------------------------------------------------------------------

## Installation

Requires Python 3.9 or newer.

``` bash
python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

------------------------------------------------------------------------

## Usage

### 1. Train the Models

``` bash
python -m src.train
```

This creates:

-   `models/best_model.joblib`
-   `models/metadata.json`
-   `reports/results.csv`
-   Evaluation plots inside `reports/figures/`

### 2. Launch Streamlit App

``` bash
streamlit run app/streamlit_app.py
```

The application predicts whether a tumour is Malignant or Benign and
displays confidence.

### 3. Run Notebook

Open:

    notebooks/breast_cancer_detection.ipynb

The notebook covers: - Exploratory Data Analysis - Data preprocessing -
Model training - Hyperparameter tuning - Evaluation - Final model
selection

------------------------------------------------------------------------

## Methodology

  -----------------------------------------------------------------------
  Step                                Decision
  ----------------------------------- -----------------------------------
  Split                               Stratified train/validation/test
                                      split

  Preprocessing                       StandardScaler inside Pipeline
                                      fitted only on training data

  Models                              Logistic Regression, Random Forest,
                                      XGBoost

  Tuning                              GridSearchCV with stratified 5-fold
                                      CV

  Evaluation priority                 Malignant recall, precision,
                                      ROC-AUC

  Test usage                          Used only for final evaluation
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Results

Held-out test set results:

  Model                 Accuracy   Precision   Recall   F1      ROC-AUC
  --------------------- ---------- ----------- -------- ------- ---------
  Logistic Regression   0.988      1.000       0.969    0.984   0.997
  Random Forest         0.988      1.000       0.969    0.984   1.000
  XGBoost               1.000      1.000       1.000    1.000   1.000

### Selected Model

**XGBoost Classifier**

### Justification

XGBoost was selected because it achieved the highest malignant recall
(1.000) while maintaining perfect precision and ROC-AUC on the held-out
test set.

------------------------------------------------------------------------

## Medical AI Considerations

-   False negatives are more costly than false positives in cancer
    detection.
-   Malignant recall is prioritised over accuracy.
-   Threshold selection is performed using validation data.
-   The test set is used only once for final reporting.

------------------------------------------------------------------------

## Limitations

-   The WDBC dataset is small with 569 samples.
-   Results may not generalise to other hospitals, devices, or
    populations.
-   This is an educational prototype and not a medical diagnosis system.

------------------------------------------------------------------------

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn,
Streamlit, Jupyter
