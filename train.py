import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib
import os
# Load data
df = pd.read_csv(r"D:\traun_s_project\Salary_Data.csv")

print(df.isnull().sum())



# Optional: Also fill or drop NaNs in features if needed
df = df.dropna()

df = df.dropna(subset=["Salary"])

# Preprocessing
X = df[["Age","Gender", "Education Level", "Job Title", "Years of Experience"]]
y = df["Salary"]

# Pipeline for encoding and model
pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ("model", RandomForestRegressor())
])

X_encoded = pd.get_dummies(X)
pipeline.fit(X_encoded, y)

os.makedirs("model", exist_ok=True)

# Save the model
joblib.dump(pipeline, "model/salary_predictor.pkl")