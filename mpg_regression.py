# Fuel Efficiency Prediction using Machine Learning
# by Oriel Michaely

import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load Dataset
df = sns.load_dataset("mpg").dropna()
print("Dataset shape:", df.shape)
print(df.head())

# 2. Select Features and Target
X = df[['horsepower']]
y = df['mpg']

# Standardize features for Ridge/Lasso
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 3. Define Models
models = {
    "Linear": LinearRegression(),
    "Ridge": Ridge(alpha=10),
    "Lasso": Lasso(alpha=0.1, max_iter=50000)
}

results = []

# 4. Train Models with Polynomial Degrees
# This loop iterates through various polynomial degrees (1, 2, 3, 5, 7)
# and trains each defined model (Linear, Ridge, Lasso) on the augmented features.
# Performance metrics (R2 and MSE) are calculated for both the training 
# and test sets to assess model complexity and generalization.
for degree in [1, 2, 3, 5, 7]:
    poly = PolynomialFeatures(degree=degree)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    for name, model in models.items():
        model.fit(X_train_poly, y_train)
        y_train_pred = model.predict(X_train_poly)
        y_test_pred = model.predict(X_test_poly)

        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)

        results.append({
            "Model": name,
            "Degree": degree,
            "Train R2": train_r2,
            "Test R2": test_r2,
            "Test MSE": test_mse
        })

# 5. Results Table
results_df = pd.DataFrame(results)
print(results_df)

# 6. Visualization: Actual vs Predicted for Best Model
# Prepare and fit the data for the best performing model (Ridge with degree=7).
# This scatter plot visually compares the actual MPG values against the predicted
# values from the final model to check the prediction accuracy.
best_model = Ridge(alpha=10)
poly = PolynomialFeatures(degree=7)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
best_model.fit(X_train_poly, y_train)
y_test_pred = best_model.predict(X_test_poly)
plt.scatter(y_test, y_test_pred, color='blue')
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.title("Actual vs Predicted MPG (Ridge, degree=7)")
os.makedirs('plots', exist_ok=True)
plt.savefig("plots/actual_vs_predicted.png", bbox_inches='tight')
plt.show()

# 7. Compare Models by Degree
# This visualization compares the Test R² performance for all three models
# (Linear, Ridge, Lasso) as the complexity (Polynomial Degree) increases.
# This helps in identifying the optimal complexity level (Bias-Variance Tradeoff).
plt.figure(figsize=(8, 5))
for model_name in results_df['Model'].unique():
    subset = results_df[results_df['Model'] == model_name]
    plt.plot(subset['Degree'], subset['Test R2'], marker='o', label=model_name)
plt.title("Test R² by Model and Polynomial Degree")
plt.xlabel("Polynomial Degree")
plt.ylabel("Test R²")
plt.legend()
plt.savefig("plots/polynomial_comparison.png", bbox_inches='tight')
plt.show()