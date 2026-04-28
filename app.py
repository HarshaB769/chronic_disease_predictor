# app.py

from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np

# Initialize the Flask application
app = Flask(__name__)

# Load the trained machine learning model
# Make sure the model file exists in the 'models' directory
try:
    model = joblib.load('models/diabetes_model.pkl')
except FileNotFoundError:
    print("Model file not found! Please run train_model.py first.")
    model = None

# Define the preventive tips
preventive_tips = {
    "High Risk": [
        "Consult a doctor for a formal diagnosis and treatment plan.",
        "Monitor your blood sugar levels regularly as advised by a healthcare professional.",
        "Adopt a balanced diet: focus on whole grains, lean proteins, and plenty of vegetables. Reduce sugar and processed foods.",
        "Engage in at least 150 minutes of moderate-intensity exercise per week, like brisk walking or cycling.",
        "Aim for a healthy weight, as even a small weight loss can make a big difference."
    ],
    "Low Risk": [
        "Maintain a healthy lifestyle to keep your risk low.",
        "Eat a balanced diet rich in fruits, vegetables, and whole grains.",
        "Stay physically active with regular exercise.",
        "Maintain a healthy weight and BMI.",
        "Get regular check-ups to monitor your health status."
    ]
}

@app.route('/')
def home():
    """Render the home page with the input form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle the prediction request from the form."""
    if model is None:
        return render_template('result.html', prediction_text="Error: Model not loaded. Please check server logs.", probability_text="", tips=[])

    try:
        # Get the form data and convert to float
        features = [float(x) for x in request.form.values()]
        
        # The order of features must match the training data:
        # Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
        final_features = [np.array(features)]

        # Make a prediction
        prediction = model.predict(final_features)
        
        # Get the probability of the positive class (class 1: has diabetes)
        probability = model.predict_proba(final_features)[0][1]

        # Determine the output and tips based on prediction
        if prediction[0] == 1:
            output = "High Risk of Diabetes"
            tips = preventive_tips["High Risk"]
        else:
            output = "Low Risk of Diabetes"
            tips = preventive_tips["Low Risk"]
        
        # Format the probability to a percentage string
        prob_text = f"Probability of having diabetes: {probability * 100:.2f}%"

        return render_template('result.html', prediction_text=output, probability_text=prob_text, tips=tips)

    except Exception as e:
        # Handle potential errors like invalid input
        error_message = f"An error occurred: {e}"
        return render_template('result.html', prediction_text=error_message, probability_text="", tips=[])

# This allows the app to be run directly from the command line
if __name__ == "__main__":
    app.run(debug=True)