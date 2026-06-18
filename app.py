import streamlit as st
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Fake News Detector")

st.write("Enter a news article below:")

news = st.text_area("News Text")

if st.button("Check News"):

    if news.strip() == "":
        st.warning("Please enter news text.")
    else:

        transformed_news = vectorizer.transform([news])

        prediction = model.predict(transformed_news)

        probability = model.predict_proba(transformed_news)

        confidence = max(probability[0]) * 100

        if prediction[0] == 1:
            st.success(
                f"Real News\nConfidence: {confidence:.2f}%"
            )
        else:
            st.error(
                f"Fake News\nConfidence: {confidence:.2f}%"
            )