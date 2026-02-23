import joblib
import pandas as pd

# Load the trained model
model = joblib.load('bank_model.pkl')
print("Model loaded successfully!\n")

# Get user input
print("Enter customer details:\n")

# Numerical inputs
age = int(input("Age: "))
balance = float(input("Balance: "))
duration = int(input("Duration (seconds): "))
campaign = int(input("Campaign contacts: "))
pdays = int(input("Days since last contact: "))
previous = int(input("Previous contacts: "))

# Categorical inputs with options
print("\nJob options: admin., technician, services, management, retired, blue-collar, unemployed, entrepreneur, housemaid, unknown, self-employed, student")
job = input("Job: ").strip()

print("Education options: primary, secondary, tertiary, unknown")
education = input("Education: ").strip()

print("Marital status options: single, married, divorced")
marital = input("Marital Status: ").strip()

print("Contact type options: cellular, telephone")
contact = input("Contact Type: ").strip()

print("Previous outcome options: success, failure, other, unknown")
poutcome = input("Previous Campaign Outcome: ").strip()

print("Housing loan options: yes, no")
housing = input("Housing Loan (yes/no): ").strip().lower()

print("Personal loan options: yes, no")
loan = input("Personal Loan (yes/no): ").strip().lower()

print("Default options: yes, no")
default = input("Default (yes/no): ").strip().lower()

print("Month options: jan, feb, mar, apr, may, jun, jul, aug, sep, oct, nov, dec")
month = input("Month: ").strip().lower()

# Check if good month for deposits
good_months = ['mar', 'dec', 'oct', 'sep']
month_quality = 1 if month in good_months else 0

# Create dataframe
customer_data = pd.DataFrame({
    'age': [age],
    'balance': [balance],
    'duration': [duration],
    'campaign': [campaign],
    'pdays': [pdays],
    'previous': [previous],
    'job': [job],
    'education': [education],
    'marital': [marital],
    'contact': [contact],
    'poutcome': [poutcome],
    'housing': [housing],
    'loan': [loan],
    'default': [default],
    'month_quality': [month_quality]
})

# Make prediction
prediction = model.predict(customer_data)[0]
probability = model.predict_proba(customer_data)[0]

# Display result
print("\n" + "="*50)
if prediction == 1:
    print("✓ YES - Customer WILL subscribe to deposit")
    print(f"Confidence: {probability[1]*100:.2f}%")
else:
    print("✗ NO - Customer will NOT subscribe to deposit")
    print(f"Confidence: {probability[0]*100:.2f}%")
print("="*50)
