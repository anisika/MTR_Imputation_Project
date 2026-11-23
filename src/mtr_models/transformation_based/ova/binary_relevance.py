from sklearn.multioutput import MultiOutputRegressor

class BinaryRelevanceRegressor:
    def __init__(self, base_estimator):
        self.model = MultiOutputRegressor(base_estimator, n_jobs=1)

    def fit(self, X, Y):
        self.model.fit(X, Y)
        return self

    def predict(self, X):
        return self.model.predict(X)