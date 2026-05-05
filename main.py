from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

class TextClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.classifier = MultinomialNB()

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_vectorized = self.vectorizer.fit_transform(X_train)
        X_test_vectorized = self.vectorizer.transform(X_test)
        self.classifier.fit(X_train_vectorized, y_train)
        y_pred = self.classifier.predict(X_test_vectorized)
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

    def predict(self, text):
        text_vectorized = self.vectorizer.transform([text])
        return self.classifier.predict(text_vectorized)

X = ["This is a positive review", "This is a negative review", "I love this product", "I hate this product"]
y = [1, 0, 1, 0]

classifier = TextClassifier()
classifier.train(X, y)
print(classifier.predict("I love this product")) 
print(classifier.predict("I hate this product")) 

X = ["This is a positive review", "This is a negative review", "I love this product", "I hate this product", "This is a great product", "This is a terrible product"]
y = [1, 0, 1, 0, 1, 0]

classifier = TextClassifier()
classifier.train(X, y)
print(classifier.predict("I love this product")) 
print(classifier.predict("I hate this product")) 

from sklearn.datasets import fetch_20newsgroups
newsgroups_train = fetch_20newsgroups(subset='train')
newsgroups_test = fetch_20newsgroups(subset='test')

X = newsgroups_train.data
y = newsgroups_train.target

classifier = TextClassifier()
classifier.train(X, y)

X = newsgroups_test.data
y = newsgroups_test.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train_vectorized = classifier.vectorizer.fit_transform(X_train)
X_test_vectorized = classifier.vectorizer.transform(X_test)

y_pred = classifier.classifier.fit(X_train_vectorized, y_train).predict(X_test_vectorized)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))