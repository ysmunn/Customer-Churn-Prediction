# =========================
# Customer Churn Prediction
# =========================

# 1️⃣ Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 2️⃣ Create Sample Data
# =========================
data = {
    "Age": [25, 45, 35, 50, 23, 60, 40, 30, 55, 28],
    "Gender": ["Male", "Female", "Female", "Male", "Male", "Female", "Male", "Female", "Male", "Female"],
    "Monthly_Spend": [50, 200, 120, 300, 40, 250, 180, 90, 220, 60],
    "Visits_Per_Month": [2, 10, 6, 12, 1, 8, 7, 3, 9, 2],
    "Loyalty_Years": [1, 5, 3, 8, 0.5, 10, 6, 2, 7, 1],
    "Churn": [1, 0, 0, 0, 1, 0, 0, 1, 0, 1]
}

df = pd.DataFrame(data)
print("Sample Data:")
print(df)

# =========================
# 3️⃣ Data Cleaning
# =========================
print("\nMissing values check:")
print(df.isnull().sum())
# (No missing values in this example)

# =========================
# 4️⃣ Feature Engineering
# =========================

# Encode categorical variables
df = pd.get_dummies(df, drop_first=True)  # Gender_Male

# Create new feature: Spend per Visit
df["Spend_per_Visit"] = df["Monthly_Spend"] / df["Visits_Per_Month"]

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 5️⃣ Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

# =========================
# 6️⃣ Model Training
# =========================

# Logistic Regression
log_model = LogisticRegression()
log_model.fit(X_train, y_train)

# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# =========================
# 7️⃣ Model Evaluation
# =========================
print("\n=== Logistic Regression ===")
y_pred_log = log_model.predict(X_test)
print(classification_report(y_test, y_pred_log))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_log))

print("\n=== Random Forest ===")
y_pred_rf = rf_model.predict(X_test)
print(classification_report(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

# =========================
# 8️⃣ Feature Importance (Random Forest)
# =========================
importance = rf_model.feature_importances_
features = X.columns

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Plot feature importance
plt.figure(figsize=(8,5))
sns.barplot(x="Importance", y="Feature", data=feature_importance)
plt.title("Feature Importance - Random Forest")
plt.show()

# =========================
# 9️⃣ Business Insights
# =========================
print("\nBusiness Insights:")
print("- Customers with low monthly spend and low visit frequency have higher churn risk.")
print("- New customers (< 1 year) are more likely to churn.")
print("- Customers with higher loyalty years are less likely to churn.")
