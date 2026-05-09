from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load('../model/kmeans_model.pkl')

def get_category(income, score):
    if income > 70 and score > 70:
        return "Premium Customers 💎"
    elif income < 40 and score < 40:
        return "Budget Customers 💰"
    elif income > 70 and score < 40:
        return "Careful Customers 🧐"
    elif income < 40 and score > 70:
        return "Risky Customers ⚠️"
    else:
        return "Average Customers 🙂"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        income = float(request.form['income'])
        score = float(request.form['score'])

        data = np.array([[income, score]])
        cluster = model.predict(data)[0]

        category = get_category(income, score)

        return render_template('index.html',
                               result=f"Cluster: {cluster}",
                               category=category)

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)