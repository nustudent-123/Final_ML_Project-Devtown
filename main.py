# ==========================================
# Final Machine Learning Project
# Customer Retail Dataset
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ==========================================
# 1. Load Dataset
# ==========================================

df = pd.read_csv("customer_retail_dataset.csv")

print("First 5 Records")
print(df.head())

print("\nDataset Info")
print(df.info())

# ==========================================
# 2. Handle Missing Values
# ==========================================

df.dropna(inplace=True)

# ==========================================
# 3. Encode Country Column
# ==========================================

le = LabelEncoder()
df['Country'] = le.fit_transform(df['Country'])

# ==========================================
# 4. Create Target Variable
# ==========================================
# Example:
# High Value Purchase = 1
# Low Value Purchase = 0

df['Target'] = np.where(
    df['Quantity'] * df['UnitPrice'] > 100,
    1,
    0
)

# ==========================================
# 5. Customer Distribution Graph
# ==========================================

plt.figure(figsize=(8,5))
df['Country'].value_counts().plot(kind='bar')
plt.title("Customer Distribution by Country")
plt.xlabel("Country")
plt.ylabel("Count")
plt.show()

# ==========================================
# 6. Select Features and Target
# ==========================================

X = df[['Quantity', 'UnitPrice', 'Country']]
y = df['Target']

# ==========================================
# 7. Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# 8. Logistic Regression
# ==========================================

lr = LogisticRegression()
lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_acc = accuracy_score(y_test, lr_pred)

print("\nLogistic Regression Accuracy")
print(lr_acc)

print("\nConfusion Matrix")
print(confusion_matrix(y_test, lr_pred))

# ==========================================
# 9. Decision Tree
# ==========================================

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

dt_acc = accuracy_score(y_test, dt_pred)

print("\nDecision Tree Accuracy")
print(dt_acc)

print("\nConfusion Matrix")
print(confusion_matrix(y_test, dt_pred))

# ==========================================
# 10. KNN
# ==========================================

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

knn_pred = knn.predict(X_test)

knn_acc = accuracy_score(y_test, knn_pred)

print("\nKNN Accuracy")
print(knn_acc)

print("\nConfusion Matrix")
print(confusion_matrix(y_test, knn_pred))

# ==========================================
# 11. Accuracy Comparison Graph
# ==========================================

models = [
    "Logistic Regression",
    "Decision Tree",
    "KNN"
]

accuracies = [
    lr_acc,
    dt_acc,
    knn_acc
]

plt.figure(figsize=(8,5))
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.show()

# ==========================================
# 12. Best Model
# ==========================================

best_model = models[np.argmax(accuracies)]
best_accuracy = max(accuracies)

print("\nBest Model:", best_model)
print("Best Accuracy:", best_accuracy)