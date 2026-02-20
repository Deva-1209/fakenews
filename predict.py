import pickle

# Load model and vectorizer
model = pickle.load(open("model/fake_news_model.pkl", "rb"))
tfidf = pickle.load(open("model/tfidf_vectorizer.pkl", "rb"))

text = input("Enter news text:\n")

text_tfidf = tfidf.transform([text])
prediction = model.predict(text_tfidf)

print("\nPrediction:", prediction[0])
