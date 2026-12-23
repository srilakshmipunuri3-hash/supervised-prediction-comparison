from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X = [
    [1.0, 1.2], [1.2, 0.9],
    [3.0, 3.2], [3.2, 2.9],
    [0.8, 1.1], [2.9, 3.1],
    [1.1, 1.0], [3.1, 3.0]
]

y = [0, 0, 1, 1, 0, 1, 0, 1]

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(random_state=42)
)

model.fit(X, y)

test_inputs = [[1.0, 0.8], [3.3, 3.0]]

print("Predictions:", model.predict(test_inputs).tolist())
