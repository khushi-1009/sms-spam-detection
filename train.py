import joblib
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# Load the dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Display first five rows
print(df.head())

# Display dataset dimensions
print("Dataset shape:", df.shape)

# Count spam and ham messages
print(df["label"].value_counts())
# Check missing values
print("\nMissing values:")
print(df.isnull().sum())
# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Remove missing values and duplicates
df = df.dropna()
df = df.drop_duplicates()

print("\nDataset shape after cleaning:")
print(df.shape)

# Convert labels into numbers
df["label"] = df["label"].map({"ham": 0, "spam": 1})

print("\nDataset after preprocessing:")
print(df.head())
# Exploratory Data Analysis

plt.figure(figsize=(6, 4))

sns.countplot(x="label", data=df)

plt.xticks([0, 1], ["Ham", "Spam"])
plt.title("SMS Spam and Ham Distribution")
plt.xlabel("Message Type")
plt.ylabel("Number of Messages")

plt.tight_layout()
plt.savefig("sms_distribution.png")
plt.show()
# Pie chart

plt.figure(figsize=(6, 6))

df["label"].value_counts().sort_index().plot(
    kind="pie",
    labels=["Ham", "Spam"],
    autopct="%1.1f%%",
    colors=["skyblue", "orange"]
)

plt.title("Percentage of Ham and Spam Messages")
plt.ylabel("")

plt.tight_layout()
plt.savefig("sms_percentage.png")
plt.show()
# Separate input and output
X = df["message"]
y = df["label"]
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining messages:", len(X_train))
print("Testing messages:", len(X_test))
# TF-IDF vectorization
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTraining feature shape:", X_train_tfidf.shape)
print("Testing feature shape:", X_test_tfidf.shape)
# Create the Naive Bayes model
model = MultinomialNB(alpha=0.1)

# Train the model
model.fit(X_train_tfidf, y_train)

print("\nModel trained successfully!")
# Predict labels for testing data
y_pred = model.predict(X_test_tfidf)

print("\nFirst 10 predicted labels:")
print(y_pred[:10])

print("\nFirst 10 actual labels:")
print(y_test.values[:10])
# Model evaluation

print("\nModel Performance:")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Ham", "Spam"]
))
# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()
# Save trained model
joblib.dump(model, "model.pkl")

# Save TF-IDF vectorizer
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")