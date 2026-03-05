## 📊 Customer Churn Prediction (End-to-End ML Project with FastAPI)
# 🚀 Project Overview

Customer churn prediction helps businesses identify customers who are likely to stop using their services.
This project builds a machine learning model to predict customer churn and deploys it using a FastAPI web API.
The project demonstrates a complete end-to-end machine learning workflow, including:
* Data preprocessing
* Feature engineering
* Model training
* Model evaluation
* Model saving
* API deployment using FastAPI
  
  ------------------------------------------------------
 # 🎯 Problem Statement

Customer retention is critical for telecom companies. Losing customers (churn) leads to revenue loss.
This project predicts whether a customer will churn (leave the service) or stay, based on features such as:
* Tenure
* Monthly charges
* Total charges
* Contract type
* Payment method
* Internet services

 -----------------------------------------------------------
 # 🛠️ Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib / Seaborn
* FastAPI
* Uvicorn
* Joblib
* Jupyter Notebook

------------------------------------------------------------
# 📂 Project Structure

customer_churn_project
│
├── data
│   └── churn_data.csv           # Dataset
├── notebooks
│   └── churn_analysis.ipynb     # EDA & experimentation
├── src
│   ├── data_processing.py       # Data cleaning & preprocessing
│   ├── train_model.py           # Model training script
│   └── predict_model.py         # Prediction functions
│
├── models
│   └── churn_model.pkl          # Trained model
│
├── images
│   ├── correlation_heatmap.png  
│   ├── churn_distribution.png
│   
├── app.py                       # FastAPI app
├── requirements.txt             # Python dependencies
└── README.md

--------------------------------------------------------------
# 📊 Dataset

The dataset contains customer information such as:
* Customer demographics
* Account information
* Services subscribed
* Billing information
* Churn status
  Target variable:
```````````````````````
  Churn
   0 → No churn
   1 → Churn
``````````````````````
----------------------------------------------------

## ⚙️ Machine Learning Workflow

# 1️⃣ Data Preprocessing

Steps performed:
* Handling missing values
* Encoding categorical variables
* Feature selection
* Train-test split

``````````````````````````````````
X = df.drop("Churn", axis=1)
y = df["Churn"]
`````````````````````````````````

# 2️⃣ Model Training

Algorithms tested:
1. Logistic Regression
2. Random Forest
Example:
``````````````````````````````
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)
````````````````````````````````````````````````````

# 3️⃣ Model Evaluation
Metrics used:
* Accuracy
* Confusion Matrix
* Classification Report
Example:
``````````````````````````````````````
from sklearn.metrics import accuracy_score

accuracy_score(y_test, y_pred)
`````````````````````````````````````````

# 4️⃣ Saving the Model
The trained model is saved using Joblib.  
`````````````````````````````````````````
import joblib

joblib.dump(model, "models/churn_model.pkl")
``````````````````````````````````````````
------------------------------------------

# 🚀 FastAPI Deployment

The trained model is deployed as an API using FastAPI.
Example prediction endpoint:
``````````````````````````````````````````
@app.post("/predict")
def predict(data: CustomerData):
    
    prediction = model.predict([[
        data.tenure,
        data.monthlycharges,
        data.totalcharges
    ]])
    
    return {"prediction": int(prediction[0])}
``````````````````````````````````````````````
--------------------------------------------------

# ▶️ Running the API

Run the FastAPI application using:
``````````````````````````````````````
uvicorn app:app --reload
``````````````````````````````````````
Then open:
`````````````````````````````````````
http://127.0.0.1:8000/docs
`````````````````````````````````````
FastAPI automatically provides an interactive API documentation (Swagger UI)

----------------------------------------------------------------------------

# 🧪 Example API Request

Example input:
`````````````````````````````````````````
{
  "tenure": 24,
  "monthlycharges": 70,
  "totalcharges": 1500
}
```````````````````````````````````````````
Example response:
```````````````````````````````````````````
{
  "prediction": 1
}
```````````````````````````````````````````
Where:
* 1 → Customer will churn
* 0 → Customer will stay
------------------------------------------
# 📈 Future Improvements

* Hyperparameter tuning
* Model monitoring
* Docker deployment
* Cloud deployment (AWS / Render / Railway)
----------------------------------------------
# 👨‍💻 Author

Machine Learning Enthusiast
Projects completed:
* Iris Prediction
* Titanic Survival Prediction
* Pima Diabetes Prediction
* Customer Churn Prediction
---------------------------------------------
# ⭐ If you like this project

Please consider starring the repository on GitHub ⭐
