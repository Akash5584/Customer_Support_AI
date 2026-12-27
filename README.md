# Customer Support AI – NLP Intent Classification

## Project Overview
Customer Support AI is a machine learning-based application that understands customer messages and automatically predicts their intent. It also suggests relevant customer support responses.

The project uses Natural Language Processing (NLP), Machine Learning, Python, MySQL, and Streamlit.

## Objectives
- Understand customer messages using NLP.
- Automatically classify customer queries into different intents.
- Predict customer intent using a trained machine learning model.
- Retrieve relevant support responses from a MySQL database.
- Provide an interactive dashboard using Streamlit.

## Technologies Used
- Python
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Machine Learning – Linear Support Vector Machine (SVM)
- Logistic Regression
- Naive Bayes
- MySQL
- Streamlit
- Pandas and Scikit-learn

## Dataset Information
- Total records: 26,872
- Categories: 11
- Intents: 27
- Missing values after cleaning: 0
- Exact duplicate records after cleaning: 0

## Model Performance
The Linear SVM model achieved approximately **99.22% accuracy** on the held-out test dataset.

## Main Features
1. Customer message input.
2. Automatic intent prediction.
3. Suggested customer support responses.
4. MySQL database integration.
5. Interactive Streamlit dashboard.

## Project Structure
```text
Customer_Support_AI/
│
├── app.py
├── Models/
│   ├── best_intent_model.pkl
│   └── tfidf_vectorizer.pkl
│
└── .streamlit/
    └── secrets.toml
```

## How to Run the Project

### 1. Install dependencies
```bash
pip install streamlit pandas scikit-learn joblib sqlalchemy pymysql
```

### 2. Configure MySQL
Create the MySQL database and import the customer support dataset into the `customer_support_data` table.

### 3. Configure database credentials
Create `.streamlit/secrets.toml` locally and add your MySQL connection details. Never upload this file or your password to GitHub.

### 4. Run the application
```bash
streamlit run app.py
```

## Example Prediction

**Customer Message:**  
I want to cancel my order.

**Predicted Intent:**  
`cancel_order`

**Output:**  
A relevant customer support response is retrieved from the MySQL database.

## Project Purpose
This project demonstrates how Artificial Intelligence, NLP, and Machine Learning can be used to automate customer support intent classification and improve customer service workflows.

## Author
Akash
