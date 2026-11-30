
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("models", exist_ok=True)

# Load processed data
df = pd.read_csv("data/processed/student_cleaned.csv")

# Exclude G1 and G2 to avoid using earlier exam grades
# when estimating final performance.
features = [
    "school", "sex", "age", "address", "famsize",
    "Pstatus", "Medu", "Fedu", "Mjob", "Fjob",
    "reason", "guardian", "traveltime", "studytime",
    "failures", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences"
]

X = df[features]
y = df["G3"]

# Identify categorical and numerical columns
categorical = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical = X.select_dtypes(
    include=["number"]
).columns.tolist()

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numerical),
    ("cat", categorical_transformer, categorical)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

# Algorithms
algorithms = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        random_state=42
    )
}

results = []
trained_models = {}

for name, algorithm in algorithms.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2_Score": round(r2, 3)
    })

    trained_models[name] = pipeline

    print(f"\n{name}")
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))

# Compare models
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("RMSE")

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Select best model using lowest RMSE
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

joblib.dump(best_model, "models/best_model.pkl")

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nBest Model:", best_name)
print("Model saved successfully!")
