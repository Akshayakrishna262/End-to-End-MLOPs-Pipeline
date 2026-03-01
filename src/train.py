import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os 
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("data/disease_large.csv")
os.makedirs('model', exist_ok=True)

X = df.drop("target", axis=1)
y = df["target"]

# Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


model = LogisticRegression(
    max_iter=500,
    C=0.3,        # Smaller C = more regularization
    solver='lbfgs'
)


# Controlled RandomForest (Reduced power)
model = RandomForestClassifier(
    n_estimators=80,      # Reduced trees
    max_depth=4,          # Small depth
    min_samples_split=10, # Prevent overfitting
    min_samples_leaf=5,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
preds = model.predict(X_test)

accuracy = accuracy_score(y_test, preds)

print("Accuracy:", round(accuracy * 100, 2), "%")
print(classification_report(y_test, preds))

# Save model
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)