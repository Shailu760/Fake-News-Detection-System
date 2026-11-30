import streamlit as st
import pickle
import re

# Load the trained model
with open("model/fake_news_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load the TF-IDF vectorizer
with open("model/tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# Clean news text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Application title
st.title("Fake News Detection System")

# Application description
st.write("Enter a news article to check its category.")

# News input
news = st.text_area("Enter News Article")

# Prediction button
if st.button("Predict News"):

    if news.strip() == "":
        st.warning("Please enter a news article.")

    else:
        cleaned_news = clean_text(news)

        news_vector = vectorizer.transform([cleaned_news])

        prediction = model.predict(news_vector)

        if prediction[0] == 0:
            st.error("Prediction: FAKE NEWS")
        else:
            st.success("Prediction: REAL NEWS")

        st.caption("This is a model prediction, not independent fact-checking.")