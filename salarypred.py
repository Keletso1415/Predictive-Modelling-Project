# Importing core libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# For model building and evaluation
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Load the dataset
file_path = r"C:\Users\nokom\OneDrive\Documents\salary_prediction_data.csv"  # make sure this file is in your working directory
data = pd.read_csv(file_path)

# Display the first few rows
print("First 5 rows of the dataset:")
print(data.head())

# Check basic info
print("\nDataset Info:")
print(data.info())

# Check for missing values
print("\nMissing Values per Column:")
print(data.isnull().sum())

# Summary statistics for numerical features
print("\nSummary Statistics:")
print(data.describe())

# Shape of dataset
print(f"\nDataset contains {data.shape[0]} rows and {data.shape[1]} columns.")

print(data.columns)

# Visualising distribution of Salary
sns.histplot(data['Salary'], kde=True)
plt.title("Distribution of Salary")
plt.xlabel("Salary (USD)")
plt.ylabel("Frequency")
plt.show()


categorical_columns = data.select_dtypes(include=['object', 'category']).columns
print(categorical_columns)

# Handle missing values (if any)
data = data.dropna()  # alternatively, you can fill missing values if necessary

# Encode categorical variables (using one-hot encoding)
data_encoded = pd.get_dummies(data, drop_first=True)

# To view all categorical columns
data.select_dtypes(include=['object']).columns

# Get frequency counts for each categorical variable
for col in data.select_dtypes(include=['object']).columns:
    print(f"\nValue counts for {col}:")
    print(data[col].value_counts())
    print("-" * 40)


# Separate features (X) and target variable (y)
X = data_encoded.drop('Salary', axis=1)
y = data_encoded['Salary']

# Split data into training and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# Initialize and train MLR model
mlr_model = LinearRegression()
mlr_model.fit(X_train, y_train)

# Make predictions
y_pred_mlr = mlr_model.predict(X_test)

# Evaluate MLR model
mae_mlr = mean_absolute_error(y_test, y_pred_mlr)
rmse_mlr = np.sqrt(mean_squared_error(y_test, y_pred_mlr))
r2_mlr = r2_score(y_test, y_pred_mlr)

print("----- Multiple Linear Regression Results -----")
print(f"MAE: {mae_mlr:.3f}")
print(f"RMSE: {rmse_mlr:.3f}")
print(f"R²: {r2_mlr:.3f}")

# Initialize and train XGBoost model
xgb_model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)
xgb_model.fit(X_train, y_train)

# Make predictions
y_pred_xgb = xgb_model.predict(X_test)

# Evaluate XGBoost model
mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
r2_xgb = r2_score(y_test, y_pred_xgb)

print("----- XGBoost Regression Results -----")
print(f"MAE: {mae_xgb:.3f}")
print(f"RMSE: {rmse_xgb:.3f}")
print(f"R²: {r2_xgb:.3f}")

# Compare the models in a table
results = pd.DataFrame({
    'Model': ['Multiple Linear Regression', 'XGBoost Regression'],
    'MAE': [mae_mlr, mae_xgb],
    'RMSE': [rmse_mlr, rmse_xgb],
    'R²': [r2_mlr, r2_xgb]
})

print("\nModel Comparison:")
print(results)

# Compare actual vs predicted values for XGBoost
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred_mlr, alpha=0.7)
plt.xlabel("Actual Salary (USD)")
plt.ylabel("Predicted Salary (USD)")
plt.title("Actual vs Predicted Salary (Multiple Linear Regression)")
plt.show()

import pandas as pd
import matplotlib.pyplot as plt

file_path = r"C:\Users\nokom\OneDrive\Documents\salary_prediction_data.csv"
df= file_path
df.hist(figsize=(12,10), bins=20, edgecolor='black')
plt.tight_layout()
plt.show()

# Visualising distribution of Salary
sns.histplot(data['Salary'], kde=True)
plt.title("Distribution of Salary")
plt.xlabel("Salary (USD)")
plt.ylabel("Frequency")
plt.show()
