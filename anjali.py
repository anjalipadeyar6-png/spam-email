from flask import Flask, render_template, request
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# 1. Create dataset using Pandas
data = {
    "email": [
        "Win a free lottery prize now",
        "Congratulations you won cash",
        "Claim your free gift today",
        "Click here to win money",
        "You have won an iPhone",
        "Get a free vacation now",
        "Limited offer buy now",
        "Earn money fast from home",
        "Claim your lottery reward",
        "You are a lucky winner",
        "Free entry in lucky draw",
        "Urgent claim your cash prize",
        "Please send me your notes",
        "Let's meet tomorrow",
        "How are you doing",
        "Your assignment is due tomorrow",
        "Please call me later",
        "I will send the project file",
        "Are you coming to college",
        "The meeting is on Monday",
        "Thank you for your help",
        "Please check your email",
        "See you in class tomorrow",
        "Can you share the document"
    ],

    "label": [
        "Spam", "Spam", "Spam", "Spam",
        "Spam", "Spam", "Spam", "Spam",
        "Spam", "Spam", "Spam", "Spam",
        "Not Spam", "Not Spam", "Not Spam",
        "Not Spam", "Not Spam", "Not Spam",
        "Not Spam", "Not Spam", "Not Spam",
        "Not Spam", "Not Spam", "Not Spam"
    ]
}

df = pd.DataFrame(data)

# 2. Prepare input and output
X = df["email"]
y = df["label"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 4. Text processing using TF-IDF
tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 5. Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 6. Calculate accuracy
predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions) * 100

# 7. Homepage
@app.route("/")
def home():
    return render_template(
        "index.html",
        accuracy=round(accuracy, 2)
    )

# 8. Email prediction
@app.route("/predict", methods=["POST"])
def predict():

    email = request.form["email"]

    if not email.strip():
        return render_template(
            "index.html",
            error="Please enter an email!",
            accuracy=round(accuracy, 2)
        )

    email_data = tfidf.transform([email])
    result = model.predict(email_data)[0]

    confidence = max(
        model.predict_proba(email_data)[0]
    ) * 100

    return render_template(
        "index.html",
        result=result,
        confidence=round(confidence, 2),
        accuracy=round(accuracy, 2),
        email=email
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
