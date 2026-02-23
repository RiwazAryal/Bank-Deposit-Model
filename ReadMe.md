# Bank Deposit Prediction Model

A machine learning project to predict whether bank customers will subscribe to term deposits.

## Project Overview

This project analyzes bank customer data and builds a classification model to predict if a customer will make a deposit. The dataset contains customer information including age, job, marital status, education, and contact details.

## Dataset

**File:** bank.csv

The dataset contains customer information with the following key features:
- **Demographics:** age, job, marital status, education
- **Banking Info:** housing loan, personal loan, previous campaign outcomes
- **Contact Details:** contact type, month, duration of last contact
- **Target:** deposit (yes/no) - whether customer subscribed to a term deposit

## Project Workflow

### 1. Exploratory Data Analysis (01_EDA.ipynb)
- Analyzed distribution of customer age by deposit status
- Checked unique values and frequencies for categorical features
- Discovered that middle-aged people (30-35) are less likely to deposit due to expenses
- Found that people over 60 tend to deposit more
- Analyzed marital status, education level, and month patterns for deposit rates

### 2. Data Preprocessing (02_Changing_Categorical_values.ipynb)
Converted categorical variables into numerical format:
- **Education:** Mapped to ordinal values (primary=0, secondary=1, tertiary=2, unknown=-1)
- **Month Quality:** Created feature marking good months for deposits (mar, dec, oct, sep)
- **Binary Columns:** Converted housing, loan, default to 0/1
- **Categorical Variables:** Applied one-hot encoding to job, marital, contact, and poutcome

### 3. Pipeline & Model Training (03_Pipeline.ipynb)
Built a complete ML pipeline:
- **Preprocessor:** Column Transformer with multiple encoding strategies
- **Model:** Random Forest Classifier (100 trees)
- **Class Weights:** Balanced to handle imbalanced dataset (more "no" than "yes")
- **Train-Test Split:** 80-20 split with stratification to maintain class distribution

### 4. Main Execution (Main.py)
Runs the complete pipeline in one script:
- Loads and preprocesses data
- Trains Random Forest model
- Evaluates with F1 score, ROC AUC, and confusion matrix
- **Saves model using joblib** for reuse without retraining
- Prints detailed evaluation metrics

## Key Results

The trained model provides:
- **Classification Metrics:** Precision, Recall, F1-Score for both classes
- **ROC AUC Score:** Measures overall model performance
- **Confusion Matrix:** Shows True Positives, True Negatives, False Positives, False Negatives

## How to Use

### Training & Saving the Model
```bash
python Main.py
```
This will:
- Train the model on 80% of data
- Evaluate on 20% test data
- Save the trained model as `bank_model.pkl`
- Print all evaluation metrics

### Loading & Using the Saved Model
```python
import joblib

# Load the saved model
model = joblib.load('bank_model.pkl')

# Make predictions on new data
predictions = model.predict(new_data)
probabilities = model.predict_proba(new_data)
```

### Interactive Predictions (prediction.py)

This will:
- Load the trained model (`bank_model.pkl`)
- Prompt you to enter customer information interactively
- Process the input through the same preprocessing pipeline
- Display whether the customer will likely subscribe to a deposit
- Show prediction confidence and probabilities

**Input Requirements:**
- Numerical: age, account balance, contact duration, campaign count, days since last contact, previous contacts
- Categorical: job, education, marital status, contact type, previous campaign outcome
- Binary: housing loan, personal loan, credit default status, contact month

## Model Architecture

**Pipeline Components:**

1. **Binary Encoder** - Converts yes/no to 0/1 (housing, loan, default)
2. **Ordinal Encoder** - Maintains order for education levels
3. **One-Hot Encoder** - Creates dummy variables for categorical features (job, marital, contact, poutcome)
4. **Passthrough** - Keeps numerical features unchanged
5. **Random Forest Classifier** - Makes final predictions

## Requirements
pandas
scikit-learn
numpy
matplotlib
joblib




## Files

- 01_EDA.ipynb- Exploratory data analysis and visualization
- 02_Changing_Categorical_values.ipynb - Data transformation and encoding
- 03_Pipeline.ipynb - Pipeline creation and model training
- Main.py - Complete script with pipeline execution and model saving
- bank.csv - Raw dataset
- bank_model.pkl - Saved trained model (generated after running Main.py)


