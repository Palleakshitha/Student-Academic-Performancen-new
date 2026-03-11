import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_excel("../data/student_performance_engineering_subjects_500.xlsx")

# Features
X = df[[
    "Attendance_%",
    "Engineering_Mathematics_Marks",
    "Data_Structures_Marks",
    "Operating_Systems_Marks",
    "Computer_Networks_Marks",
    "Database_Management_Marks",
    "Assignment_Marks",
    "Reading_Time_hrs",
    "Writing_Time_hrs"
]]

# Target
y = df["CGPA"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
model.fit(X_train, y_train)

# Save model + feature names
joblib.dump((model, X.columns.tolist()), "model.pkl")

print("✅ Model trained successfully and saved!")