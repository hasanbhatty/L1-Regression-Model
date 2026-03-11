import numpy as np 
from sklearn.linear_model import Ridge

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([1, 2, 1.3, 3.75, 2.25])

model = Ridge(alpha=1.0)
model.fit(X, y)

print("Co-efficient", model.coef_)
print("intercept:", model.intercept_)