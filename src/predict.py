import joblib

def predict(data):

    model = joblib.load("models/churn_model.pkl")

    prediction = model.predict(data)

    return prediction