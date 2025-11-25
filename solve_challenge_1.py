import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from field_data_processor import FieldDataProcessor

# Setup data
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

print("--- Question 1 ---")
# How many predictors do we originally have in our dataset, and which of these are categorical in nature?
# Exclude Field_ID
predictors = [col for col in dataset.columns if col != 'Standard_yield' and col != 'Field_ID']
print(f"Number of predictors: {len(predictors)}")
categorical = dataset[predictors].select_dtypes(include=['object']).columns.tolist()
print(f"Categorical predictors: {categorical}")

print("\n--- Question 2 ---")
# Dummy variable encoding
dataset_encoded = pd.get_dummies(dataset.drop('Field_ID', axis=1), drop_first=True)
# How many independent variables do we now have? (Exclude Standard_yield)
independent_vars = [col for col in dataset_encoded.columns if col != 'Standard_yield']
print(f"Number of independent variables after encoding: {len(independent_vars)}")

print("\n--- Question 3 ---")
# Correlation with Standard_yield
correlation = dataset_encoded.corr()['Standard_yield'].abs().sort_values(ascending=False)
print("Top correlations with Standard_yield:")
print(correlation.head(10))
# 3rd highest absolute correlation (excluding itself)
print(f"3rd highest absolute correlation: {correlation.index[3]}") # 0 is itself, 1 is 1st, 2 is 2nd, 3 is 3rd? No.
# 0: Standard_yield (1.0)
# 1: Highest
# 2: 2nd Highest
# 3: 3rd Highest
print(f"Variable at index 3 (4th item): {correlation.index[3]}")

print("\n--- Question 5 ---")
# Fit OLS and check p-values
# Rename columns to be compatible with statsmodels formula (remove spaces, special chars if any, though get_dummies usually makes them okay-ish but might have spaces in values)
# Actually, dataset_encoded columns might have spaces if original values had spaces.
# Let's check columns
print(dataset_encoded.columns)
# It's safer to use sm.OLS with X and y directly instead of formula to avoid naming issues, or rename columns.
import statsmodels.api as sm
X = dataset_encoded.drop('Standard_yield', axis=1)
y = dataset_encoded['Standard_yield']
X = sm.add_constant(X)
# Ensure all boolean are int
X = X.astype(float) 

model = sm.OLS(y, X).fit()
p_values = model.pvalues
significant = p_values[p_values < 0.05]
print("Significant variables (p < 0.05):")
print(significant)
