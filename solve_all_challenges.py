import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LassoCV, RidgeCV, Ridge, LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from field_data_processor import FieldDataProcessor
import sys

# Redirect output to file
sys.stdout = open('solutions.txt', 'w')

# --- Setup ---
config_params = {
    "sql_query": """
            SELECT *
            FROM geographic_features
            LEFT JOIN weather_features USING (Field_ID)
            LEFT JOIN soil_and_crop_features USING (Field_ID)
            LEFT JOIN farm_management_features USING (Field_ID)
            """,
    "db_path": 'sqlite:///Maji_Ndogo_farm_survey_small.db',
    "columns_to_rename": {'Annual_yield': 'Crop_type', 'Crop_type': 'Annual_yield'},
    "values_to_rename": {'cassaval': 'cassava', 'wheatn': 'wheat', 'teaa': 'tea'},
    "weather_csv_path": "https://raw.githubusercontent.com/Explore-AI/Public-Data/master/Maji_Ndogo/Weather_station_data.csv",
    "weather_mapping_csv": "https://raw.githubusercontent.com/Explore-AI/Public-Data/master/Maji_Ndogo/Weather_data_field_mapping.csv",
    "regex_patterns" : {
            'Rainfall': r'(\d+(\.\d+)?)\s?mm',
            'Temperature': r'(\d+(\.\d+)?)\s?C',
            'Pollution_level': r'=\s*(-?\d+(\.\d+)?)|Pollution at \s*(-?\d+(\.\d+)?)'
            },
}

field_processor = FieldDataProcessor(config_params)
field_processor.process()
field_df = field_processor.df
dataset = field_df.drop("Weather_station", axis=1)

# --- Challenge 1 ---
print("--- Challenge 1 ---")
# Q1
predictors = [col for col in dataset.columns if col != 'Standard_yield' and col != 'Field_ID']
categorical = dataset[predictors].select_dtypes(include=['object']).columns.tolist()
print(f"Q1: Predictors={len(predictors)}, Categorical={categorical}")

# Q2
dataset_encoded = pd.get_dummies(dataset.drop('Field_ID', axis=1), drop_first=True)
independent_vars = [col for col in dataset_encoded.columns if col != 'Standard_yield']
print(f"Q2: Independent vars={len(independent_vars)}")

# Q3
correlation = dataset_encoded.corr()['Standard_yield'].abs().sort_values(ascending=False)
print(f"Q3: 3rd highest correlation (excluding self) is {correlation.index[3]} with value {correlation.iloc[3]}")

# Q5
X = dataset_encoded.drop('Standard_yield', axis=1)
y = dataset_encoded['Standard_yield']
X = sm.add_constant(X.astype(float))
model = sm.OLS(y, X).fit()
p_values = model.pvalues
significant = p_values[p_values < 0.05].index.tolist()
print(f"Q5: Significant vars (p<0.05): {significant}")

# --- Challenge 2 ---
print("\n--- Challenge 2 ---")
# Q6
# Check correlations
pairs = [
    ('Plot_size', 'Crop_type_tea'),
    ('Pollution_level', 'Soil_type_Rocky'), # Soil_type_Rocky might not exist if dropped or not present
    ('Crop_type_cassava', 'Soil_type_Sandy'),
    ('Min_temperature_C', 'Elevation')
]
print("Q6: Correlations:")
for p1, p2 in pairs:
    if p1 in dataset_encoded.columns and p2 in dataset_encoded.columns:
        print(f"{p1} vs {p2}: {dataset_encoded[p1].corr(dataset_encoded[p2])}")
    else:
        print(f"{p1} or {p2} not in columns")

# Q7
print(f"Q7: F-statistic: {model.fvalue}, Prob(F-statistic): {model.f_pvalue}")

# Q8
reduced_vars = ['Pollution_level', 'Crop_type_coffee', 'Crop_type_tea', 'Location_Rural_Sokoto', 'Soil_type_Silt', 'Soil_type_Volcanic']
# Note: Annual_yield is in the list in the question but it's not a predictor? 
# Wait, "Annual_yield" was renamed to "Crop_type" and vice versa in config?
# "columns_to_rename": {'Annual_yield': 'Crop_type', 'Crop_type': 'Annual_yield'}
# So original 'Annual_yield' became 'Crop_type'. Original 'Crop_type' became 'Annual_yield'.
# The question says "Annual_yield" is in the list.
# Let's check if 'Annual_yield' is in dataset_encoded.
# If 'Annual_yield' is the target, it shouldn't be a predictor.
# But the target is 'Standard_yield'.
# 'Annual_yield' (the renamed one) is likely a feature now?
# In the data dictionary: "Annual_yield: Annual yield from the field... (DUMMY VARIABLE - Removed)"
# But in the config, it was swapped.
# Let's check columns of dataset_encoded.
# If 'Annual_yield' is present, use it.
reduced_cols = [c for c in reduced_vars if c in dataset_encoded.columns]
if 'Annual_yield' in dataset_encoded.columns:
    reduced_cols.append('Annual_yield')

X_reduced = dataset_encoded[reduced_cols]
X_reduced = sm.add_constant(X_reduced.astype(float))
model_reduced = sm.OLS(y, X_reduced).fit()
print(f"Q8: Full AIC: {model.aic}, Reduced AIC: {model_reduced.aic}")
print(f"Q8: Full Adj. R2: {model.rsquared_adj}, Reduced Adj. R2: {model_reduced.rsquared_adj}")

# --- Challenge 3 ---
print("\n--- Challenge 3 ---")
# Q11
# dataset['Temperature_Range'] = dataset['Max_temperature_C'] - dataset['Min_temperature_C']
# But we need to do this on the original dataset before encoding or just calculate it.
dataset['Temperature_Range'] = dataset['Max_temperature_C'] - dataset['Min_temperature_C']
print("Q11: Created Temperature_Range")

# Q15
# Ridge interpretation
X_ridge = np.array([[0.5, 0.2, 0.1], [0.9, 0.3, 0.5], [0.3, 0.8, 0.2]])
y_ridge = np.array([0.7, 0.6, 0.8])
ridge_model = Ridge(alpha=0.1).fit(X_ridge, y_ridge)
print(f"Q15: Ridge coefs: {ridge_model.coef_}")

# --- Challenge 4 ---
print("\n--- Challenge 4 ---")
# Q16
# Split data
X_dt = dataset_encoded.drop('Standard_yield', axis=1)
y_dt = dataset_encoded['Standard_yield']
X_train, X_test, y_train, y_test = train_test_split(X_dt, y_dt, test_size=0.2, random_state=42)
dt_model = DecisionTreeRegressor(max_depth=2, random_state=42)
dt_model.fit(X_train, y_train)

# Prediction
# The input vector in the question is long. I need to match it to columns.
# The question provides a list of values.
# Assuming the order matches X_train.columns
input_values = [864.66138, -8.12890218821531, -8.311822719284072, 16.274624300000003, 1237.7200000000003, -3.4100000000000006, 36.410000000000004,
16.5,0.682, 6.7863323423108195, 0.09379352739936421, 1.4300000000000002, 0.8264890400277934,0.0,0.0,0.0,0.0,0.0,0.0,1.1,0.0,0.0,1.1,0.0, 0.0,0.0,0.0,0.0,0.0]
# Wait, the input list has 29 values?
# Let's check len(X_train.columns)
print(f"Q16: Number of features: {len(X_train.columns)}")
print(f"Q16: Number of input values: {len(input_values)}")
# If they match, predict.
if len(X_train.columns) == len(input_values):
    pred = dt_model.predict([input_values])
    print(f"Q16: Prediction: {pred[0]}")
else:
    print("Q16: Feature count mismatch")

# Q17
y_pred_dt = dt_model.predict(X_test)
rmse_dt = np.sqrt(mean_squared_error(y_test, y_pred_dt))
print(f"Q17: RMSE: {rmse_dt}")

# Q20
dt_model_5 = DecisionTreeRegressor(max_depth=5, random_state=42)
dt_model_5.fit(X_train, y_train)
y_pred_dt_5 = dt_model_5.predict(X_test)
rmse_dt_5 = np.sqrt(mean_squared_error(y_test, y_pred_dt_5))
print(f"Q20: RMSE (depth=5): {rmse_dt_5}, Improved? {rmse_dt_5 < rmse_dt}")

# --- Challenge 6 ---
print("\n--- Challenge 6 ---")
# Q26
def train_rf_model(rf_model, X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    return rf_model, r2, mse

rf = RandomForestRegressor(max_depth=15, random_state=42)
_, r2_rf, mse_rf = train_rf_model(rf, X_dt, y_dt)
print(f"Q26: R2: {r2_rf}, MSE: {mse_rf}")

# Q27
rf_150 = RandomForestRegressor(n_estimators=150, random_state=42)
_, _, mse_150 = train_rf_model(rf_150, X_dt, y_dt)
rf_200 = RandomForestRegressor(n_estimators=200, random_state=42)
_, _, mse_200 = train_rf_model(rf_200, X_dt, y_dt)
print(f"Q27: MSE 150: {mse_150}, MSE 200: {mse_200}")

# Q29
rf_200_fitted = rf_200 # It was fitted inside the function but not returned fitted? 
# Ah, the function returns the fitted model.
rf_200_fitted, _, _ = train_rf_model(RandomForestRegressor(n_estimators=200, random_state=42), X_dt, y_dt)
importances = pd.Series(rf_200_fitted.feature_importances_, index=X_dt.columns).sort_values(ascending=False)
print("Q29: Top 3 features:")
print(importances.head(3))

