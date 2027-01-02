# Breast Cancer Detection System

A machine learning pipeline that classifies breast tumours as **Malignant** or **Benign** using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset, with an interactive Streamlit application for prediction.

> **Disclaimer:** This project is intended for educational purposes only and is not a medical diagnosis tool.

**Repository:** [GitHub – Breast Cancer Detection](https://github.com/Arya165web/breast-cancer-detection)

## Live Demo

Try the deployed application here: [Breast Cancer Detection – Live Application](https://breast-cancer-detection-arya-bachchuwar.streamlit.app/)
---

## 📸 Application Screenshots

### Home Page
![Application Home](screenshots/Home%20Page.png)

### Benign Prediction
![Benign Prediction](screenshots/Benign%20Prediction.png)

### Malignant Prediction
![Malignant Prediction](screenshots/Malignant%20Prediction.png)

## Highlights

- Three machine learning models compared: Logistic Regression, Random Forest and XGBoost.
- Hyperparameter tuning using `GridSearchCV` with stratified 5-fold cross-validation and ROC-AUC scoring.
- Leakage-free preprocessing using a scikit-learn Pipeline.
- Malignant cases treated as the positive class to prioritise cancer detection.
- Model selection prioritises malignant recall, followed by precision and ROC-AUC.
- Decision threshold selected using validation data.
- Interactive Streamlit application with prediction probabilities and confidence scores.

---

## Dataset

The **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset contains 569 samples and 30 numeric features computed from digitised images of fine needle aspirates (FNA) of breast masses.

**Class distribution:**
- Benign: 357 samples
- Malignant: 212 samples

The dataset is loaded directly through scikit-learn:

```python
from sklearn.datasets import load_breast_cancer
```

No external dataset files are required.

---

## Project Structure

```text
breast-cancer-detection/
│
├── app/
│   └── streamlit_app.py
│
├── models/
│   ├── best_model.joblib
│   └── metadata.json
│
├── notebooks/
│   └── breast_cancer_detection.ipynb
│
├── reports/
│   ├── results.csv
│   └── figures/
│       ├── confusion_matrix_logistic_regression.png
│       ├── confusion_matrix_random_forest.png
│       ├── confusion_matrix_xgboost.png
│       └── roc_curves_test.png
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── models.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
├── screenshots/
│   ├── Home Page.png
│   ├── Benign Prediction.png
│   └── Malignant Prediction.png
|
├── config.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

**Requirements:** Python 3.9 or newer.

### 1. Clone the repository

```bash
git clone https://github.com/Arya165web/breast-cancer-detection.git
cd breast-cancer-detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
.venv\Scripts\activate.bat
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

---

## Usage

### 1. Train the Models

```bash
python -m src.train
```

The training pipeline performs data splitting, preprocessing, hyperparameter tuning, model evaluation and final model selection.

Generated files:

- `models/best_model.joblib`
- `models/metadata.json`
- `reports/results.csv`
- Evaluation plots inside `reports/figures/`

### 2. Launch the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

The application allows users to enter tumour measurements and obtain a Benign or Malignant prediction with associated probability and confidence information.

### 3. Run the Jupyter Notebook

Open:

```text
notebooks/breast_cancer_detection.ipynb
```

The notebook covers:

- Exploratory Data Analysis
- Data preprocessing
- Model training
- Hyperparameter tuning
- Model evaluation
- Final model selection

---

## Methodology

| Step                  | Approach                                             |
|-----------------------|------------------------------------------------------|
| Dataset splitting     | Stratified train, validation and test split          |
| Preprocessing         | StandardScaler inside a scikit-learn Pipeline        |
| Models                | Logistic Regression, Random Forest and XGBoost       |
| Hyperparameter tuning | GridSearchCV with stratified 5-fold cross-validation |
| Scoring               | ROC-AUC                                              |
| Model selection       | Malignant recall, precision and ROC-AUC              |
| Final evaluation      | Held-out test set                                    |
| Threshold selection   | Validation set (recall-focused)                      |

The scaler is fitted within the training pipeline to prevent information leakage during cross-validation.

---

## Results

**Held-out test set performance:**

| Model               | Accuracy | Precision | Recall  | F1-score | ROC-AUC |
|---------------------|----------|-----------|---------|----------|---------|
| Logistic Regression | 98.84%   | 100.00%   | 96.88%  | 98.41%   | 99.71%  |
| Random Forest       | 98.84%   | 100.00%   | 96.88%  | 98.41%   | 100.00% |
| XGBoost             | 100.00%  | 100.00%   | 100.00% | 100.00%  | 100.00% |

Model selection was performed using validation-set performance. Test-set results are reported only for final evaluation and were not used to select the model.

### Selected Model

**Logistic Regression**

Logistic Regression was selected based on validation performance, achieving the highest validation ROC-AUC of 0.9977 while maintaining 100% malignant recall. It also provides a simpler and more interpretable model. The held-out test set was reserved for final evaluation rather than model selection.

The selected model's test-set performance:

- Accuracy: 98.84%
- Precision: 100.00%
- Recall: 96.88%
- F1-score: 98.41%
- ROC-AUC: 99.71%
- Decision threshold: approximately 0.407

---

## Medical AI Considerations

- False negatives are particularly costly in cancer detection.
- Malignant recall is prioritised over accuracy during model selection.
- Decision threshold selection is performed using validation data.
- The held-out test set is reserved for final performance evaluation.

---

## Limitations

- The WDBC dataset contains only 569 samples.
- Results may not generalise to other hospitals, devices or populations.
- Performance on a single held-out test set does not establish clinical reliability.
- This project is an educational machine learning prototype and must not be used for medical diagnosis or treatment decisions.

---

## Tech Stack

- **Programming:** Python
- **Data Processing:** NumPy, pandas
- **Machine Learning:** scikit-learn, XGBoost
- **Visualisation:** Matplotlib, Seaborn
- **Application:** Streamlit
- **Notebook Environment:** Jupyter
- **Model Persistence:** Joblib
