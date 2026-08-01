import os
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load('emotion_model.joblib')

def get_keywords(text, model):
    vectorizer = model.named_steps['tfidfvectorizer']
    classifier = model.named_steps['logisticregression']
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    word_importance = dict(zip(feature_names, coefs))
    words = text.lower().split()
    found_keywords = []
    for word in words:
        if word in word_importance:
            if abs(word_importance[word]) > 0.5:
                found_keywords.append(word)
    return list(set(found_keywords))

@app.route('/shutdown', methods=['POST'])
def shutdown():
    os._exit(0)

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    highlights = []
    text_input = ""
    if request.method == 'POST':
        text_input = request.form['text']
        pred_idx = model.predict([text_input])[0]
        prediction = 'pos' if pred_idx == 1 else 'neg'
        highlights = get_keywords(text_input, model)
    return render_template('index.html', prediction=prediction, highlights=highlights, text_input=text_input)

if __name__ == '__main__':
    app.run(port=5000)
