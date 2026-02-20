import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("model/fake_news_model.pkl", "rb"))
tfidf = pickle.load(open("model/tfidf_vectorizer.pkl", "rb"))

st.set_page_config(page_title="Fake News Detection", layout="centered")

st.title("📰 Fake News Detection App")
st.write("Enter a news article to check whether it is **FAKE** or **REAL**.")

news_text = st.text_area("News Text")

if st.button("Check News"):
    if news_text.strip() == "":
        st.warning("Please enter some news text.")
    else:
        vectorized_text = tfidf.transform([news_text])
        result = model.predict(vectorized_text)

        if result[0] == "FAKE":
            st.error("❌ This news is FAKE")
        else:
            st.success("✅ This news is REAL")
