from flask import Flask, render_template, request
import joblib

# Chargement du model et du vectorizer
model = joblib.load('./models/review_model.pkl')
vectorizer = joblib.load('./models/vectorizer.pkl')

app = Flask(__name__)

def pred_review(review):
    review_vector = vectorizer.transform([review])
    pred = model.predict(review_vector)
    return pred[0]

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = ''
    if request.method == 'POST':
        review = request.form['review']
        prediction = pred_review(review)
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)