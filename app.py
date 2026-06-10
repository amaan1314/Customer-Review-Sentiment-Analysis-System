import streamlit as st
import pickle
import re
import string
import nltk

from nltk.corpus import stopwords

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

model = pickle.load(
    open("sentiment_model.pkl", "rb")
)

vectorizer = pickle.load(
    open("vectorizer.pkl", "rb")
)

def clean_text(text):

    text = text.lower()

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(
        r'[%s]' % re.escape(string.punctuation),
        '',
        text
    )

    text = re.sub(r'\d+', '', text)

    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

st.set_page_config(
    page_title="Sentiment Analysis System",
    page_icon="🎬"
)

st.title("🎬 Customer Review Sentiment Analysis")

st.write(
    "Enter a review and predict whether it is Positive or Negative."
)

review = st.text_area(
    "Enter Review Here"
)

if st.button("Analyze Sentiment"):

    cleaned_review = clean_text(review)

    review_vector = vectorizer.transform(
        [cleaned_review]
    )

    prediction = model.predict(
        review_vector
    )[0]

    if prediction == 1:

        st.success(
            "Positive 😊"
        )

    else:

        st.error(
            "Negative 😔"
        )