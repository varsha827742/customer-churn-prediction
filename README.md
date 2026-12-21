# Customer Churn Prediction Using Machine Learning

## Project Overview
This project predicts whether a telecom customer is likely to leave the company using Machine Learning techniques.

The application allows users to enter customer details and receive a churn prediction along with the estimated churn probability.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Seaborn

## Machine Learning Models
- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier
- Balanced Logistic Regression

## Selected Model
Scaled Balanced Logistic Regression

- Accuracy: 74.02%
- Churn Recall: 79%

## Features
- Customer information input
- Customer churn prediction
- Churn probability percentage
- Interactive Streamlit web application

## Project Structure
```text
Customer_Churn_Prediction/
├── model/
├── app.py
├── requirements.txt
└── README.md
```

## How to Run the Project

1. Install the required packages:

```bash
pip install -r requirements.txt
```

2. Run the application:

```bash
python -m streamlit run app.py
```

3. Open the local URL displayed in the terminal.

## Project Objective
To help telecom companies identify customers who may leave their services and take steps to improve customer retention.