# Linear Regression Model Development and Evaluation



Import Required Libraries
-------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

-------------------------------
 1. Dataset Acquisition & Preparation
-------------------------------
print(" Loading California Housing dataset...")
california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['MedHouseVal'] = california.target  # Target variable

print("\n Dataset Preview:")
print(df.head())

print("\n Dataset Info:")
print(df.info())

print("\n Summary Statistics:")
print(df.describe())

-------------------------------
 2. Data Splitting (80/20)
-------------------------------
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n Data split complete: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples")

-------------------------------
3. Linear Regression Model Training & Evaluation
-------------------------------
model = LinearRegression()
model.fit(X_train, y_train)
print("\n Model training complete.")

 Generate predictions
y_pred = model.predict(X_test)

 Calculate evaluation metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n Evaluation Metrics:")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"R-squared (R²): {r2:.4f}")

-------------------------------
 4. Results Visualization
-------------------------------
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, color='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Median House Value")
plt.ylabel("Predicted Median House Value")
plt.title("Predicted vs. Actual Values")
plt.grid(True)
plt.tight_layout()
plt.savefig("predicted_vs_actual.png", dpi=300)
plt.show()

-------------------------------
5. Interpretation
-------------------------------
print("\n Interpretation:")
print(f"- The RMSE of {rmse:.2f} indicates the average prediction error magnitude.")
print(f"- The MAE of {mae:.2f} shows the average absolute difference between predicted and actual values.")
print(f"- The R² score of {r2:.2f} suggests that the model explains {r2*100:.1f}% of the variance in housing prices.")
