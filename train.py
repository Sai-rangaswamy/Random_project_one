import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset
df = pd.read_csv("ds_salaries.csv")

# Select important features
df = df[[
    "experience_level",
    "job_title",
    "company_size",
    "employee_residence",
    "salary_in_usd"
]]

# Encode categorical data
le_dict = {}

for col in ["experience_level", "job_title", "company_size", "employee_residence"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Split data
X = df.drop("salary_in_usd", axis=1)
y = df["salary_in_usd"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Save model + encoders
joblib.dump(model, "model.pkl")
joblib.dump(le_dict, "encoders.pkl")

print("Training complete!")