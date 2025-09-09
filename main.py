import pandas as pd
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
import joblib

# Télécharger les stopwords et wordnet pour lemmatizer
nltk.download('stopwords')
nltk.download('wordnet')

data = pd.read_csv('./data/reviews.csv')
# print(data.head())

# Prétraitement
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    # Tout en majuscule
    text = text.lower()
    # Supprimer ponctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Suppression stopwords + lemmatizer
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(words)

x = data['message'].apply(preprocess)
y = data['label']

vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words='english')
x_vectorizer = vectorizer.fit_transform(x)
x_train, x_test, y_train, y_test = train_test_split(
    x_vectorizer,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearSVC()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
# Accuracy
acc = accuracy_score(y_test, y_pred)
# Precision
prec = precision_score(y_test, y_pred, pos_label='positive')
# Recall
rec = recall_score(y_test, y_pred, pos_label='positive')
# F1-score
f1 = f1_score(y_test, y_pred, pos_label='positive')

print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1-score:", f1)

joblib.dump(model, './models/review_model.pkl')
joblib.dump(vectorizer, './models/vectorizer.pkl')

def review_pred(review):
    review_vector = vectorizer.transform([review])
    pred = model.predict(review_vector)
    return pred[0]

while True:
    review = input('Enter a review (or type "exit" to quit) :') 
    if review.lower() == 'exit':
        print("Exiting program.")
        break
    print(review_pred(review))
