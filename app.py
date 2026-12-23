
import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

# Application heading
st.title("📩 SMS Spam Detector")

st.write(
    "Detect whether an SMS message is spam or ham "
    "using Machine Learning."
)

# User input
message = st.text_area(
    "Enter your SMS message:",
    placeholder="Type your message here...",
    height=150
)

# Prediction button
if st.button("Predict Message"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:
        # Convert text into numerical features
        transformed_message = vectorizer.transform([message])

        # Predict message category
        prediction = model.predict(transformed_message)[0]

        # Display result
        if prediction == 1:
            st.error("🚨 This message is SPAM!")
        else:
            st.success("✅ This message is HAM (Not Spam).")

# Footer
st.divider()

st.caption(
    "Built using Python, Scikit-learn, "
    "TF-IDF, Naive Bayes and Streamlit."
)
