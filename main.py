import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

data = pd.read_csv("SMSSpamCollection", sep="\t", header=None)

data.columns = ["Label", "Message"]

print("Number of Rows and Columns:")
print(data.shape)

print(data.head())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nNumber of Spam and Ham Messages:")
print(data["Label"].value_counts())

data["Label"] = data["Label"].map({"ham": 0, "spam": 1})

print("\nAfter Converting Labels:")
print(data.head())

X = data["Message"]
y = data["Label"]

print("\nFirst 5 Messages:")
print(X.head())

print("\nFirst 5 Labels:")
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Messages:", len(X_train))
print("Testing Messages:", len(X_test))

vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Train the AI model
model = MultinomialNB()

model.fit(X_train, y_train)

print("\n🎉 AI Model Trained Successfully!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy*100:.2f}%")

user_message = input("Enter your message: ")

message = [user_message]

message_vector = vectorizer.transform(message)

prediction = model.predict(message_vector)

if prediction[0] == 1:
    print("\nPrediction: 🚫 Spam")
else:
    print("\nPrediction: ✅ Ham")