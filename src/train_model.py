import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE

df = pd.read_csv("data/raw/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Handling imbalance using SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# LOGISTIC REGRESSION
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_resampled, y_train_resampled)

lr_pred = lr_model.predict(X_test)

print("\nLogistic Regression Report:")
print(classification_report(y_test, lr_pred))

joblib.dump(lr_model, "models/logistic_regression_fraud.pkl")
print("Logistic Regression model saved")
print(">>> Starting Random Forest Training <<<")

# RANDOM FOREST
rf_model = RandomForestClassifier(
    n_estimators=30,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_resampled, y_train_resampled)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Report:")
print(classification_report(y_test, rf_pred))

joblib.dump(rf_model, "models/random_forest_fraud.pkl")
print("Random Forest model saved")

