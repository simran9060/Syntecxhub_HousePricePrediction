# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Step 1: Load Dataset
# You can use any housing dataset (like Boston or CSV file)
# Example using sklearn dataset
from sklearn.datasets import fetch_california_housing

data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['Price'] = data.target

# Step 2: Explore Data
print(df.head())
print(df.info())
print(df.describe())

# Step 3: Check missing values
print(df.isnull().sum())

# Step 4: Visualization (optional)
sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
plt.title("Feature Correlation")
plt.show()

# Step 5: Select Features & Target
X = df.drop('Price', axis=1)
y = df['Price']

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 8: Predictions
y_pred = model.predict(X_test)

# Step 9: Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("RMSE:", rmse)
print("R² Score:", r2)

# Step 10: Coefficients Interpretation
coeff_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("\nFeature Importance:")
print(coeff_df)

# Step 11: Save Model
joblib.dump(model, "house_price_model.pkl")
print("\nModel saved successfully!")

# Step 12: Example Prediction
sample = X_test.iloc[0].values.reshape(1, -1)
prediction = model.predict(sample)
print("\nSample Prediction:", prediction)