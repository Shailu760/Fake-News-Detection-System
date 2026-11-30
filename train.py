import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Step 1: Load datasets
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

# Step 2: Add labels
fake["label"] = 0
real["label"] = 1

# Step 3: Combine datasets
data = pd.concat([fake, real], ignore_index=True)

# Step 4: Prepare news content
data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")
data["content"] = data["title"] + " " + data["text"]

# Step 5: Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

data["content"] = data["content"].apply(clean_text)

# Step 6: Convert text using TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X = vectorizer.fit_transform(data["content"])

# Step 7: Separate features and labels
y = data["label"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display results
print("Dataset splitting completed!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
from sklearn.linear_model import LogisticRegression

# Step 8: Create the model
model = LogisticRegression(max_iter=1000)

# Train the model
print("Training the model...")

model.fit(X_train, y_train)

print("Model training completed successfully!")
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 9: Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("----------------")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
import pickle
import os

# Step 10: Create model folder
os.makedirs("model", exist_ok=True)

# Save trained machine learning model
with open("model/fake_news_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save TF-IDF vectorizer
with open("model/tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("\nModel saved successfully!")
print("Vectorizer saved successfully!")