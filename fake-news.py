# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load dataset
# Replace with your file path, e.g. "fake_news_dataset.csv"
df = pd.read_csv("fake_news_dataset.csv")

# Step 3: Check columns
print(df.columns)

# Assume dataset has: id, title, author, text, label (0 = Real, 1 = Fake)
df = df.fillna('')  # Fill missing values

# Step 4: Feature engineering
df['content'] = df['title'] + ' ' + df['author'] + ' ' + df['text']

X = df['content']
y = df['label']

# Step 5: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Step 6: TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Step 7: Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Step 8: Predictions
y_pred = model.predict(X_test_tfidf)

# Step 10: Try prediction on new text
sample_news = ["This is the content of article 3. It contains detailed analysis and reports"]
sample_tfidf = vectorizer.transform(sample_news)
print("Prediction:", model.predict(sample_tfidf))  # 0 = Real, 1 = Fake