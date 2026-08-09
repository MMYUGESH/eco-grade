import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np

# Load data
df = pd.read_csv("data/train_part1_clean_ingredients.csv").dropna()

# TF-IDF
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(df["clean_ingredients"])
y = df["environmental_score_grade"]

# Train Model
clf = LogisticRegression(max_iter=1000, multi_class='multinomial')
clf.fit(X, y)

# Get feature names
feature_names = np.array(vectorizer.get_feature_names_out())

# Extract top features for A and E
print("=== INGREDIENTS INFLUENCING GRADE A ===")
class_A_idx = list(clf.classes_).index('a')
top_A_indices = clf.coef_[class_A_idx].argsort()[-15:][::-1]
for i in top_A_indices:
    print(f"{feature_names[i]}: {clf.coef_[class_A_idx][i]:.4f}")

print("\n=== INGREDIENTS INFLUENCING GRADE E ===")
class_E_idx = list(clf.classes_).index('e')
top_E_indices = clf.coef_[class_E_idx].argsort()[-15:][::-1]
for i in top_E_indices:
    print(f"{feature_names[i]}: {clf.coef_[class_E_idx][i]:.4f}")
