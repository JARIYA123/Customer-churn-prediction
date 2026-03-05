import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def train_model(X, y):

    model = RandomForestClassifier()

    model.fit(X, y)

    joblib.dump(model, "models/churn_model.pkl")

    return model