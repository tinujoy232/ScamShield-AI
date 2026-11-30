# 🛡️ ScamShield AI – SMS Spam Detection System

## 📌 About the Project
ScamShield AI is a Machine Learning based SMS Spam Detection System developed using Python. It analyses text messages and classifies them into two categories: **Spam** and **Ham**.

The project aims to help users identify unwanted and potentially fraudulent SMS messages through a simple and interactive web application.

## 🎯 Objectives
- Detect spam and suspicious SMS messages.
- Classify messages as Spam or Ham.
- Apply Machine Learning techniques for text classification.
- Provide an easy-to-use interface for message scanning.

## 🧠 Technologies Used
- **Programming Language:** Python
- **Machine Learning Algorithm:** Multinomial Naive Bayes
- **Feature Extraction:** TF-IDF
- **Web Framework:** Streamlit
- **Libraries:** Pandas, Scikit-learn, Joblib

## 📂 Dataset
The project uses the SMS Spam Collection Dataset, which contains text messages labelled as:
- **Ham:** Legitimate messages.
- **Spam:** Unwanted messages.

## ⚙️ How It Works
1. The user enters an SMS message.
2. TF-IDF converts the text into numerical features.
3. The Multinomial Naive Bayes model analyses the features.
4. The application displays the predicted category and model scores.

## 🚀 How to Run the Project

Clone the repository:

```bash
git clone https://github.com/tinujoy232/ScamShield-AI.git
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 📊 Features
- SMS Spam and Ham classification.
- Prediction scores.
- Interactive Streamlit interface.
- Detection history.
- Analytics dashboard.
- Security awareness tips.

## 🔮 Future Improvements
- Suspicious URL detection.
- Support for multiple languages.
- Improved model performance.
- Larger and more diverse datasets.

## 👩‍💻 Developed By
**TINU JOY**

Machine Learning Project – ScamShield AI

---

*This project was developed for educational purposes. Predictions are not a guarantee that a message is safe or fraudulent
