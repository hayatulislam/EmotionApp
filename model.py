import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import joblib

def train_big_model():
    df = pd.read_csv('training_data.csv', encoding='latin-1', names=['sentiment', 'id', 'date', 'query', 'user', 'text'])
    df = df[['text', 'sentiment']]
    df['sentiment'] = df['sentiment'].replace(4, 1)
    df = df.dropna()

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=100000, stop_words='english'),
        LogisticRegression(max_iter=1000)
    )

    model.fit(df['text'], df['sentiment'])
    joblib.dump(model, 'emotion_model.joblib')

if __name__ == "__main__":
    train_big_model()
