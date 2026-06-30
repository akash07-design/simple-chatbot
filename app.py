import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import random

# Step 1: Training data - patterns and their intent tags
training_data = [
    ("hi", "greeting"),
    ("hello", "greeting"),
    ("hey there", "greeting"),
    ("good morning", "greeting"),
    ("bye", "goodbye"),
    ("see you later", "goodbye"),
    ("goodbye", "goodbye"),
    ("thanks", "thanks"),
    ("thank you", "thanks"),
    ("thanks a lot", "thanks"),
    ("what is your name", "name"),
    ("who are you", "name"),
    ("what can you do", "help"),
    ("help me", "help"),
]

# Step 2: Responses for each intent
responses = {
    "greeting": ["Hello! How can I help you today?", "Hi there!"],
    "goodbye": ["Goodbye! Have a great day!", "See you later!"],
    "thanks": ["You're welcome!", "Anytime!"],
    "name": ["I'm a simple chatbot built with Python."],
    "help": ["I can chat with you about basic things. Try saying hi, bye, or thanks!"],
}

# Step 3: Prepare training data
patterns = [item[0] for item in training_data]
labels = [item[1] for item in training_data]

# Step 4: Convert text to numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(patterns)

# Step 5: Train the model
model = MultinomialNB()
model.fit(X, labels)

# Step 6: Function to get a response
def get_response(user_input):
    user_vector = vectorizer.transform([user_input])
    predicted_intent = model.predict(user_vector)[0]
    return random.choice(responses[predicted_intent])

# Step 7: Streamlit web interface
st.title("🤖 My Simple Chatbot")
st.write("Type a message below and chat with the bot!")

if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.chat_input("Type your message...")

if user_input:
    st.session_state.messages.append(("user", user_input))
    bot_reply = get_response(user_input)
    st.session_state.messages.append(("bot", bot_reply))

for sender, msg in st.session_state.messages:
    if sender == "user":
        st.chat_message("user").write(msg)
    else:
        st.chat_message("assistant").write(msg)