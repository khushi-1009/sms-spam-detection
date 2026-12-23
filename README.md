# 📩 SMS Spam Detection Using Machine Learning

## 📌 Project Overview

An SMS Spam Detection system that classifies text messages as Spam or Ham (Not Spam) using Natural Language Processing (NLP) and Machine Learning.

The project uses TF-IDF vectorization and the Multinomial Naive Bayes algorithm to classify messages. It also features an interactive Streamlit web application for real-time predictions.

## 🚀 Features

- SMS spam classification
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- TF-IDF feature extraction
- Multinomial Naive Bayes classification
- Hyperparameter experimentation
- Interactive Streamlit interface
- Real-time message prediction

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 📊 Dataset

The project uses the SMS Spam Collection dataset from the UCI Machine Learning Repository.

| Description | Count |
|---|---:|
| Total messages loaded | 5,572 |
| Ham messages | 4,825 |
| Spam messages | 747 |
| Duplicate rows removed | 403 |
| Cleaned dataset | 5,169 |
| Training samples | 4,135 |
| Testing samples | 1,034 |
| TF-IDF features | 7,680 |

Dataset source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## 🧠 Machine Learning Workflow

1. Dataset collection
2. Data cleaning
3. Label encoding
4. Exploratory Data Analysis
5. Train-test splitting
6. TF-IDF vectorization
7. Model training
8. Model evaluation
9. Hyperparameter experimentation
10. Streamlit application

## 📈 Model Performance

Algorithm: Multinomial Naive Bayes

| Metric | Before Tuning | After Tuning |
|---|---:|---:|
| Accuracy | 95.26% | 98.26% |
| Precision (Spam) | 100% | 97.48% |
| Recall (Spam) | 62.60% | 88.55% |
| F1-score (Spam) | 77.00% | 92.80% |

Changing the smoothing parameter alpha from 1.0 to 0.1 improved spam detection.

These are experimental results obtained using the same test split for model comparison. Further cross-validation and independent testing would provide a more rigorous evaluation.

## 📉 Data Visualization

### SMS Distribution

![SMS Distribution](sms_distribution.png)

### Percentage of Ham and Spam Messages

![SMS Percentage](sms_percentage.png)

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## 📂 Project Structure

    SMS-Spam-Detection/
    ├── dataset/
    │   └── SMSSpamCollection
    ├── train.py
    ├── app.py
    ├── model.pkl
    ├── vectorizer.pkl
    ├── sms_distribution.png
    ├── sms_percentage.png
    ├── confusion_matrix.png
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## ⚙️ Installation and Usage

Install the required dependencies:

    pip install -r requirements.txt

To retrain the machine learning model:

    python train.py

To launch the Streamlit application:

    streamlit run app.py

Open the local URL displayed in the terminal.

## 🔮 Future Improvements

- Compare multiple machine learning algorithms
- Perform cross-validation and systematic hyperparameter tuning
- Improve detection of unfamiliar spam patterns
- Deploy the application online
- Support multiple languages

## 📚 Learning Outcomes

Through this project, I gained practical experience in Natural Language Processing, data preprocessing, feature extraction, machine learning classification, model evaluation and web application development.

## 👩‍💻 Author

Khushi

Developed as a hands-on Machine Learning and NLP mini project.
## 🌐 Live Demo

[Try the SMS Spam Detector](https://khushi-sms-spam-detector.streamlit.app)