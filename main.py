# ---------------------------------------------------------------
# Sports vs Politics Text Classification 
#
# This project compares three ML models:
# 1. Multinomial Naive Bayes
# 2. Logistic Regression
# 3. Linear SVM
#
# Feature Representation: TF-IDF (with unigrams + bigrams)
# ---------------------------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score


# ---------------------------
# Load Data
# ---------------------------
def load_data():
    with open("sports.txt", "r", encoding="utf-8") as f:
        sports = f.readlines()

    with open("politics.txt", "r", encoding="utf-8") as f:
        politics = f.readlines()

    texts = sports + politics
    labels = ["SPORT"] * len(sports) + ["POLITICS"] * len(politics)

    return texts, labels


# ---------------------------
# Main Execution
# ---------------------------
def main():

    print("Loading dataset...")
    texts, labels = load_data()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.3, random_state=42
    )

    print("Total samples:", len(texts))
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words='english',
        ngram_range=(1, 2)
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # -------------------------
    # Model 1: Naive Bayes
    # -------------------------
    nb_model = MultinomialNB()
    nb_model.fit(X_train_vec, y_train)
    nb_pred = nb_model.predict(X_test_vec)

    # -------------------------
    # Model 2: Logistic Regression
    # -------------------------
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_vec, y_train)
    lr_pred = lr_model.predict(X_test_vec)

    # -------------------------
    # Model 3: Linear SVM
    # -------------------------
    svm_model = LinearSVC()
    svm_model.fit(X_train_vec, y_train)
    svm_pred = svm_model.predict(X_test_vec)

    # -------------------------
    # Evaluation
    # -------------------------
    print("\nModel Comparison Results:\n")

    print("Naive Bayes Accuracy:",
          accuracy_score(y_test, nb_pred))
    print(classification_report(y_test, nb_pred))

    print("Logistic Regression Accuracy:",
          accuracy_score(y_test, lr_pred))
    print(classification_report(y_test, lr_pred))

    print("Linear SVM Accuracy:",
          accuracy_score(y_test, svm_pred))
    print(classification_report(y_test, svm_pred))


if __name__ == "__main__":
    main()
