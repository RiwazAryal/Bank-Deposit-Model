import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib

# Load data
df = pd.read_csv("bank.csv")

# Feature Engineering - Month Quality
good_months = ['mar', 'dec', 'oct', 'sep']
df['month_quality'] = df['month'].apply(lambda x: 1 if x in good_months else 0)
df.drop('month', axis=1, inplace=True)

# Map target variable
df['deposit'] = df['deposit'].map({'yes': 1, 'no': 0})

# Split X and y
X = df.drop('deposit', axis=1)
y = df['deposit']

# Define column groups
binary_cols = ['housing', 'loan', 'default']
ordinal_cols = ['education']
ohe_cols = ['job', 'marital', 'contact', 'poutcome']
numerical_cols = ['age', 'balance', 'duration', 'campaign', 'pdays', 'previous', 'month_quality']

# Preprocessor
preprocessor = ColumnTransformer(transformers=[
    ('binary', OrdinalEncoder(), binary_cols),
    ('ordinal', OrdinalEncoder(categories=[['primary', 'secondary', 'tertiary', 'unknown']]), ordinal_cols),
    ('ohe', OneHotEncoder(drop='first', handle_unknown='ignore'), ohe_cols),
    ('num', 'passthrough', numerical_cols)
])

# Pipeline
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
])

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train model
print("Training model...")
pipeline.fit(X_train, y_train)
print("Model trained!")

# Evaluate
y_pred = pipeline.predict(X_test)
print("\n" + "="*50)
print("MODEL EVALUATION")
print("="*50)
print(classification_report(y_test, y_pred, target_names=['No Deposit', 'Yes Deposit']))
print("ROC AUC Score:", roc_auc_score(y_test, pipeline.predict_proba(X_test)[:,1]))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print("\nConfusion Matrix:")
print(f"True Negative: {tn}, False Positive: {fp}")
print(f"False Negative: {fn}, True Positive: {tp}")
print("="*50 + "\n")

# Save model with joblib
joblib.dump(pipeline, 'bank_model.pkl')
print("Model saved as 'bank_model.pkl'")

# To load model later:
# loaded_pipeline = joblib.load('bank_model.pkl')
# predictions = loaded_pipeline.predict(new_data)
