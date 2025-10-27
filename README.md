## 🧠 Fuel Efficiency Prediction using Machine Learning

### 📘 Project Overview

This project explores how different machine learning models can be used to predict **vehicle fuel efficiency (MPG)** based on engine features such as horsepower.
The goal was to understand how model complexity (polynomial degree) and regularization (Ridge, Lasso) affect performance and overfitting.

---

### 🧩 Dataset

The dataset used is the **“mpg” dataset** from the `seaborn` library.
It contains real-world data about car models, including:

* Cylinders
* Horsepower
* Weight
* Acceleration
* Model year
* MPG (miles per gallon – target variable)

```python
import seaborn as sns
df = sns.load_dataset("mpg").dropna()
```

---

### 🚀 Installation
To run this project, install the dependencies using pip:

    pip install scikit-learn matplotlib seaborn pandas numpy

---

### ⚙️ Methodology

1. **Data Preparation**

   * Removed rows with missing values (`dropna()`).
   * Selected relevant features (e.g., horsepower → mpg).
   * Split data into **train/test sets** (80% / 20%).

2. **Modeling**

   * Implemented **Polynomial Regression** with degrees 1–7.
   * Applied **Ridge** and **Lasso** regularization to reduce overfitting.
   * Compared model performance across degrees and algorithms.

3. **Evaluation Metrics**

   * Mean Squared Error (MSE)
   * Mean Absolute Error (MAE)
   * Root Mean Squared Error (RMSE)
   * R² Score

4. **Visualization**

   * Scatter plots of actual vs predicted MPG.
   * Model comparison plots by degree.
   * Ridge vs Lasso performance comparison.

---

### 📊 Example Results

| Model  | Degree | Train R² | Test R² | Test MSE |
| ------ | ------ | -------- | ------- | -------- |
| Linear | 1      | 0.61     | 0.56    | 22.15    |
| Ridge  | 2      | 0.69     | 0.64    | 18.02    |
| Lasso  | 5      | 0.69     | 0.64    | 18.13    |
| Ridge  | 7      | 0.70     | 0.66    | 17.02    |

🧩 As the polynomial degree increases, the model fits training data better,
but regularization (Ridge/Lasso) helps prevent overfitting and improves test performance.

---

### 💻 Technologies Used

* **Python 3.x**
* **Pandas**, **NumPy** – data processing
* **Seaborn**, **Matplotlib** – visualization
* **Scikit-learn** – modeling, regularization, and evaluation

---

### 🎯 Key Takeaways

* Higher polynomial degrees can cause overfitting — regularization is crucial.
* Ridge regression performed best overall on unseen test data.
* Understanding trade-offs between bias and variance is key to ML success.

---

### 🧠 Author

**Oriel Michaely**
Computer Science Student | Machine Learning & AI Enthusiast
📍 Open University of Israel