# DATA SCIENCE JOB SALARIES PROJECT


# ===================== IMPORT LIBRARIES =====================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

# ===================== STEP 1: LOAD DATA =====================
df = pd.read_csv("Cleaned_Data_Science_Salaries.csv")

print("Dataset Loaded Successfully ✅")
print(df.head())

# ===================== STEP 2: DATA CLEANING =====================
print("\nBefore Cleaning Shape:", df.shape)

df.drop_duplicates(inplace=True)

if "salary_usd" in df.columns:
    df.rename(columns={"salary_usd": "salary"}, inplace=True)

print("After Cleaning Shape:", df.shape)

# ===================== STEP 3: EDA =====================

# Histogram
plt.figure(figsize=(6,4))
df["salary"].hist(bins=30)
plt.title("Salary Distribution")
plt.show()

# Bar Chart - Experience Level
plt.figure(figsize=(6,4))
df.groupby("experience_level")["salary"].mean().plot(kind="bar")
plt.title("Average Salary by Experience Level")
plt.show()

# Bar Chart - Company Size
plt.figure(figsize=(6,4))
df.groupby("company_size")["salary"].mean().plot(kind="bar")
plt.title("Average Salary by Company Size")
plt.show()

# Pie Chart - Experience Distribution
plt.figure(figsize=(6,6))
df["experience_level"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Experience Level Distribution")
plt.ylabel("")
plt.show()

# Line Chart - Year Trend
if "work_year" in df.columns:
    df.groupby("work_year")["salary"].mean().plot(kind="line")
    plt.title("Yearly Salary Trend")
    plt.show()

# ===================== STEP 4: FEATURE ENGINEERING =====================
df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop("salary", axis=1)
y = df_encoded["salary"]

# ===================== STEP 5: TRAIN TEST SPLIT =====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===================== STEP 6: MODEL BUILDING =====================

# 1️⃣ Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# 2️⃣ Random Forest
rf = RandomForestRegressor()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# 3️⃣ XGBoost
xgbr = xgb.XGBRegressor()
xgbr.fit(X_train, y_train)
xgb_pred = xgbr.predict(X_test)

# ===================== STEP 7: MODEL EVALUATION =====================

def evaluate(name, y_true, y_pred):
    print(f"\nModel: {name}")
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("MSE:", mean_squared_error(y_true, y_pred))
    print("R2 Score:", r2_score(y_true, y_pred))

evaluate("Linear Regression", y_test, lr_pred)
evaluate("Random Forest", y_test, rf_pred)
evaluate("XGBoost", y_test, xgb_pred)

# ===================== STEP 8: SAVE PREDICTIONS =====================

results = pd.DataFrame({
    "Actual Salary": y_test,
    "LR_Predicted": lr_pred,
    "RF_Predicted": rf_pred,
    "XGB_Predicted": xgb_pred
})

results.to_csv("PPT_Type_Model_Predictions.csv", index=False)

print("\nProject Completed Successfully 🚀")