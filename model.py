import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# 1. Load data
df = pd.read_csv("spam.csv")

# 2. Correct columns
X = df['v2']   # message
y = df['v1'].map({'ham': 0, 'spam': 1})   # label → number

# 3. Vectorize
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

# 4. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train
model = LinearSVC()
model.fit(X_train, y_train)

# 6. Save (use correct folder)
joblib.dump(model, "Models/svm_model.pkl")
joblib.dump(vectorizer, "Models/vectorizer.pkl")

print("✅ Model saved")