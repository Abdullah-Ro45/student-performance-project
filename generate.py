import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

print("Step 1: Data Collection (Creating synthetic student data)...")
np.random.seed(42)
n_students = 500

# Generating realistic student metrics
study_hours = np.random.uniform(1, 10, n_students)
attendance = np.random.uniform(50, 100, n_students)
prev_score = np.random.uniform(40, 100, n_students)
assignment_score = np.random.uniform(40, 100, n_students)

# Final marks depend on these factors + some random noise
final_marks = (0.35 * (study_hours * 10)) + (0.25 * attendance) + (0.25 * prev_score) + (0.15 * assignment_score) + np.random.normal(0, 4, n_students)
final_marks = np.clip(final_marks, 0, 100) # Ensure marks stay between 0 and 100

df = pd.DataFrame({
    'Study_Hours': study_hours,
    'Attendance': attendance,
    'Previous_Score': prev_score,
    'Assignments_Score': assignment_score,
    'Final_Marks': final_marks
})

# Inject missing values and duplicates to fulfill data cleaning requirements
df.loc[15, 'Study_Hours'] = np.nan
df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
df.to_csv('raw_student_data.csv', index=False)

print("Step 2: Data Preprocessing...")
df = pd.read_csv('raw_student_data.csv')
df = df.dropna() # Handle missing values
df = df.drop_duplicates() # Remove duplicates

# Split features and target
X = df[['Study_Hours', 'Attendance', 'Previous_Score', 'Assignments_Score']]
y = df['Final_Marks']

# Split dataset into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalize/Scale data (Crucial for distance-based and linear models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

df.to_csv('cleaned_student_data.csv', index=False)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Steps 4, 5 & 6: Model Building, Training, and Evaluation...")
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

best_model = None

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)
    
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f"--- {name} ---")
    print(f"MAE: {mae:.2f} | MSE: {mse:.2f} | R² Score: {r2:.2f}\n")
    
    if name == "Random Forest":
        best_model = model
        # Save actual vs predicted for the EDA dashboard
        results_df = pd.DataFrame({'Actual': y_test, 'Predicted': predictions})
        results_df.to_csv('student_predictions.csv', index=False)

print("Saving the recommended Random Forest model...")
with open('student_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("Setup complete! Ready to run app.py.")