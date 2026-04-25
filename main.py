import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib
import os


# LOAD DATA
full_df = pd.read_csv('files/source_report.csv', dtype=str)
df = full_df.copy()

# DATES
date_cols = [
    'Leaver Departure Date',
    'Submission Date',
    'Estimated Start Date',
    'Actual Start Date'
]

df[date_cols] = df[date_cols].apply(pd.to_datetime, errors='coerce')

# FILTERING
df = df[df['Request Status'] == 'Hired']
df = df[df['Actual Start Date'].notna()]

# TARGETS
df['real_duration_days'] = (
    df['Actual Start Date'] - df['Submission Date']
).dt.days

df['human_error_days'] = (
    df['Actual Start Date'] - df['Estimated Start Date']
).dt.days

df = df[df['real_duration_days'] >= 0]


# FEATURE ENGINEERING
df['submission_month'] = df['Submission Date'].dt.month
df['submission_quarter'] = df['Submission Date'].dt.quarter
df['submission_is_summer'] = df['Submission Date'].dt.month.isin([7, 8]).astype(int)

df['days_to_leaver'] = (
    df['Leaver Departure Date'] - df['Submission Date']
).dt.days

df['is_replacement'] = (df['Employment Type'] == 'Replacement').astype(int)

df['leaver_already_left'] = (df['days_to_leaver'] < 0).astype(int)
df['leaver_far_future'] = (df['days_to_leaver'] > 90).astype(int)

df['Replacement Type'] = df['Replacement Type'].fillna('None')


# DROP UNUSED / LEAKAGE COLS
drop_cols = [
    'ID',
    'Country',
    'Request Status',
    'Offer Accepted',
    'Submission Date',
    'Leaver Departure Date',
    'Actual Start Date',
    'Estimated Start Date',
    'human_error_days',
    'Medical Exams Required',
    'Number of Approval Levels',
    'Recruitment Reason'
]

df_model = df.drop(columns=[c for c in drop_cols if c in df.columns])


# SPLIT FEATURES / TARGET
X = df_model.drop(columns=['real_duration_days'])
y = df_model['real_duration_days']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# HUMAN BASELINE
human_errors_test = df.loc[X_test.index, 'human_error_days']
mae_human = mean_absolute_error(y_test, human_errors_test)


# FEATURE TYPES
categorical_cols = [
    'Department',
    'Employment Type',
    'City',
    'Work Mode',
    'Replacement Type',
    'Position Level',
    'Recruitment Type',
]

numeric_cols = [c for c in X.columns if c not in categorical_cols]


# PREPROCESSOR
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OrdinalEncoder(
            handle_unknown='use_encoded_value',
            unknown_value=-1
        ), categorical_cols),
        ('num', 'passthrough', numeric_cols)
    ]
)

# XGBOOST MODEL
xgb_pipeline = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('model', XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    ))
])

xgb_pipeline.fit(X_train, y_train)

y_pred = xgb_pipeline.predict(X_test)


# METRICS
mae_xgb = mean_absolute_error(y_test, y_pred)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred))
r2_xgb = r2_score(y_test, y_pred)


# RESULTS
results = pd.DataFrame({
    'Model': ['Human (Estimated Start)', 'XGBoost'],
    'MAE (days)': [mae_human, mae_xgb]
})

print("\nHUMAN VS MODEL")
print(results)


metrics = pd.DataFrame({
    'Metric': ['MAE', 'RMSE', 'R²'],
    'XGBoost': [mae_xgb, rmse_xgb, r2_xgb]
})

print("\nMODEL METRICS (XGBoost)")
print(metrics)


# IMPROVEMENT
improvement = mae_human - mae_xgb

print(
    f"\nImprovement over human estimate: {improvement:.2f} days "
    f"({(1 - mae_xgb / mae_human) * 100:.1f}%)"
)

# SAVE MODEL
os.makedirs("models", exist_ok=True)

joblib.dump(xgb_pipeline, "models/xgb_start_date_model.pkl")

print("Model saved to models/xgb_start_date_model.pkl")