import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from scipy.stats import pearsonr, spearmanr

df = pd.read_csv("Coffe_sales (2).csv")     

print("Shape:", df.shape)

print("\n===== Data Quality Analysis =====")
print("Missing Values:\n", df.isnull().sum())
print("\nData Info:")
print(df.info())

numeric_cols = df.select_dtypes(include=[np.number]).columns
outliers_detected = {}
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outlier_count = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
    if outlier_count > 0:
        outliers_detected[col] = outlier_count

if outliers_detected:
    print(f"\nOutliers Detected: {outliers_detected}")
else:
    print("\nNo significant outliers detected.")

cat_cols = df.select_dtypes(include=["object"]).columns

label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

X = df.drop("money", axis=1)
y = df["money"]

print("\n===== Feature Correlation with Target =====")
correlations = df.corr()['money'].sort_values(ascending=False)
print(correlations)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

models = {
    "RandomForest": RandomForestRegressor(),
    "ExtraTrees": ExtraTreesRegressor(),
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(),
    "GradientBoosting": GradientBoostingRegressor(),
    "DecisionTree": DecisionTreeRegressor(),
    "KNN": KNeighborsRegressor(),
    "ElasticNet": ElasticNet(),
    "Lasso": Lasso(),
    "SVR": SVR()
}

results = []

def eval_model(name, model):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)

    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)

    mae = mean_absolute_error(y_test, preds)
    
    cv_score = cross_val_score(model, X_train, y_train, cv=5, scoring='r2').mean()

    return [name, r2, rmse, mae, mse, cv_score]

for name, model in models.items():
    results.append(eval_model(name, model))

results_df = pd.DataFrame(
    results,
    columns=["Model", "R2", "RMSE", "MAE", "MSE", "CV_Score"]
).sort_values(by="R2", ascending=False)

print("\n===== Algorithm Comparison =====")
print(results_df)

baseline_rf = RandomForestRegressor()
baseline_rf.fit(X_train, y_train)
baseline_pred = baseline_rf.predict(X_test)

baseline_r2 = r2_score(y_test, baseline_pred)

baseline_mse = mean_squared_error(y_test, baseline_pred)
baseline_rmse = np.sqrt(baseline_mse)

baseline_mae = mean_absolute_error(y_test, baseline_pred)

pearson_b, _ = pearsonr(y_test, baseline_pred)
spearman_b, _ = spearmanr(y_test, baseline_pred)

print("\n===== Baseline RandomForest =====")
print("R2       :", baseline_r2)
print("RMSE     :", baseline_rmse)
print("MAE      :", baseline_mae)
print("MSE      :", baseline_mse)
print("Pearson  :", pearson_b)
print("Spearman :", spearman_b)

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': baseline_rf.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\n===== Feature Importance (Baseline Model) =====")
print(feature_importance)
print(f"\nTop 3 Most Important Features:\n{feature_importance.head(3).to_string(index=False)}")


improved_rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    random_state=42
)

improved_rf.fit(X_train, y_train)
improved_pred = improved_rf.predict(X_test)

improved_r2 = r2_score(y_test, improved_pred)

improved_mse = mean_squared_error(y_test, improved_pred)
improved_rmse = np.sqrt(improved_mse)

improved_mae = mean_absolute_error(y_test, improved_pred)

pearson_i, _ = pearsonr(y_test, improved_pred)
spearman_i, _ = spearmanr(y_test, improved_pred)

print("\n===== Improved RandomForest (After Tuning) =====")
print("R2       :", improved_r2)
print("RMSE     :", improved_rmse)
print("MAE      :", improved_mae)
print("MSE      :", improved_mse)
print("Pearson  :", pearson_i)
print("Spearman :", spearman_i)

improved_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': improved_rf.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\n===== Feature Importance (Improved Model) =====")
print(improved_importance)

print("\n===== Before vs After Summary =====")
print(f"Baseline R²        = {baseline_r2:.4f}")
print(f"Improved R²        = {improved_r2:.4f}")
print(f"Baseline RMSE      = {baseline_rmse:.4f}")
print(f"Improved RMSE      = {improved_rmse:.4f}")
print(f"Baseline MAE       = {baseline_mae:.4f}")
print(f"Improved MAE       = {improved_mae:.4f}")
print(f"Baseline MSE       = {baseline_mse:.4f}")
print(f"Improved MSE       = {improved_mse:.4f}")
print(f"Baseline Pearson   = {pearson_b:.4f}")
print(f"Improved Pearson   = {pearson_i:.4f}")
print(f"Baseline Spearman  = {spearman_b:.4f}")
print(f"Improved Spearman  = {spearman_i:.4f}")