# Machine Learning Example – Decision Tree Classifier

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. Load Dataset
iris = load_iris()
X = iris.data            # features
y = iris.target          # labels

# 2. Split into train & test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. Create Model
model = DecisionTreeClassifier()

# 4. Train Model
model.fit(X_train, y_train)

# 5. Predict on test data
y_pred = model.predict(X_test)

# 6. Check Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# 7. Predict a new sample
sample = [[5.0, 3.6, 1.4, 0.2]]  # sepal length, width, petal length, width
prediction = model.predict(sample)
print("Prediction for new sample:", iris.target_names[prediction][0])
