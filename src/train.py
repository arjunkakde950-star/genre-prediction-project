import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression 

# Load dataset
df = pd.read_csv("data/tv-shows.csv")

# Drop missing values
df = df.dropna()

# Target variable
y = df['listed_in']

# Feature: description (important)
X = df['description']

# Convert text to numbers
tfidf = TfidfVectorizer(max_features=10000, stop_words='english')
X = tfidf.fit_transform(X)

# Encode target
le = LabelEncoder()
y = le.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred, average='weighted'))

# -------------------------------
# Logistic Regression Model
# -------------------------------

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

print("\nLogistic Regression Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("F1 Score:", f1_score(y_test, y_pred_lr, average='weighted'))

# -------------------------------
# Explainability (Feature Importance)
# -------------------------------

import matplotlib.pyplot as plt

importances = model.feature_importances_

plt.hist(importances, bins=20)
plt.title("Feature Importance Distribution")
plt.xlabel("Importance")
plt.ylabel("Frequency")
plt.show()

