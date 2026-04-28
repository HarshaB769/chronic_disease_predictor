# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

print("--- Model Training Started ---")

# 1. Load the dataset
data = pd.read_csv('data/diabetes.csv')
print("Dataset loaded successfully.")

# 2. Prepare the data
# Check for missing values (though this dataset is clean)
# For simplicity, we'll assume no critical missing values that need complex handling.
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# 3. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Data split into training and testing sets.")

# 4. Initialize and train the Logistic Regression model
model = LogisticRegression(solver='liblinear', max_iter=1000) # liblinear is good for small datasets
model.fit(X_train, y_train)
print("Model trained successfully.")

# 5. Evaluate the model (optional, but good practice)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {acc * 100:.2f}%")

# 6. Save the trained model
# The model will be saved in the 'models' directory
joblib.dump(model, 'models/diabetes_model.pkl')
print("Model saved to models/diabetes_model.pkl")
print("--- Model Training Complete ---")