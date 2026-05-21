
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, confusion_matrix


iris = load_iris()

X = iris.data      # features
y = iris.target    # labels

print("Dataset loaded successfully!")
print("Feature shape:", X.shape)
print("Target shape:", y.shape)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nData split done!")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature scaling completed!")


print("\n--- KNN MODEL ---")


knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)


y_pred_knn = knn.predict(X_test)


knn_accuracy = accuracy_score(y_test, y_pred_knn)
knn_cm = confusion_matrix(y_test, y_pred_knn)

print("KNN Accuracy:", knn_accuracy)
print("KNN Confusion Matrix:\n", knn_cm)



print("\n--- LOGISTIC REGRESSION MODEL ---")


lr = LogisticRegression(max_iter=200)
lr.fit(X_train, y_train)


y_pred_lr = lr.predict(X_test)


lr_accuracy = accuracy_score(y_test, y_pred_lr)
lr_cm = confusion_matrix(y_test, y_pred_lr)

print("Logistic Regression Accuracy:", lr_accuracy)
print("Confusion Matrix:\n", lr_cm)