import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("emails_1000.csv")

x = df['subject']
y = df['label']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.1, random_state=42)

model = Pipeline([
    ('CV', CountVectorizer()),
    ('MNB', MultinomialNB())
])

model.fit(x_train, y_train)

st.title("📧 Email Classifier — Sipun & Lichi 💌")
st.write("This app predicts whether the message is **Ham (Real)** or **Spam (Fake)**")

user_input = st.text_area("Enter an email or message here:")

if st.button("Predict"):
    if user_input.strip() != "":
        result = model.predict([user_input])
        if result[0] == 'ham':
            st.success("💖 Hey Sipun, Message From Lichi 💌")
        else:
            st.error("🚨 Spam Alert! This message might not be from Lichi 😅")
    else:
        st.warning("Please enter a message first!")

st.write("Model Accuracy:", model.score(x_test, y_test))
