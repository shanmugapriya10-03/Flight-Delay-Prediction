import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, accuracy_score, f1_score)
from xgboost import XGBRegressor, XGBClassifier
from preprocess import preprocess_data

print("Loading data...")
df = pd.read_csv("data/flights.csv")

X, y_reg, y_clf, scaler, features = preprocess_data(df)

X_train, X_test, yr_train, yr_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42)
_, _, yc_train, yc_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42)

print("Training regression model...")
reg_model = XGBRegressor(n_estimators=200, max_depth=6,
                         learning_rate=0.1, random_state=42)
reg_model.fit(X_train, yr_train)
yr_pred = reg_model.predict(X_test)
print(f"  MAE  : {mean_absolute_error(yr_test, yr_pred):.2f}")
print(f"  RMSE : {np.sqrt(mean_squared_error(yr_test, yr_pred)):.2f}")
print(f"  R2   : {r2_score(yr_test, yr_pred):.3f}")

print("Training classification model...")
clf_model = XGBClassifier(n_estimators=200, max_depth=6,
                          learning_rate=0.1, eval_metric='logloss',
                          random_state=42)
clf_model.fit(X_train, yc_train)
yc_pred = clf_model.predict(X_test)
print(f"  Accuracy : {accuracy_score(yc_test, yc_pred):.3f}")
print(f"  F1 Score : {f1_score(yc_test, yc_pred):.3f}")

joblib.dump(reg_model, "models/reg_model.pkl")
joblib.dump(clf_model, "models/clf_model.pkl")
joblib.dump(scaler,    "models/scaler.pkl")
joblib.dump(features,  "models/features.pkl")

print("\nAll models saved successfully!")
