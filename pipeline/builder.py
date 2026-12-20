import os
import pickle

from core.dataset import Dataset
from core.linear_regression import LinearRegression
from utils import metrics
from utils.preprocessing import StandardScaler


class HousePricePredictionSystem:
    """Objet final assemblé par le Builder pour prédire les prix immobiliers."""

    def __init__(
        self,
        model,
        features,
        x_scaler=None,
        y_scaler=None,
        evaluation=None,
    ):
        self.model = model
        self.features = features
        self.x_scaler = x_scaler if x_scaler is not None else StandardScaler()
        self.y_scaler = y_scaler if y_scaler is not None else StandardScaler()
        self.evaluation = evaluation or {}

    def predict(self, X):
        Xs = self.x_scaler.transform(X)
        ys = self.model.predict(Xs)
        return self.y_scaler.inverse_transform(ys.reshape(-1, 1)).ravel()

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        self.evaluation = {
            "MAE": metrics.mae(y_test, y_pred),
            "RMSE": metrics.rmse(y_test, y_pred),
            "R2": metrics.r2(y_test, y_pred),
        }
        return self.evaluation

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


class HousePriceModelBuilder:
    """Builder construisant étape par étape un HousePricePredictionSystem complet."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._dataset = None
        self._features = None
        self._X_train = None
        self._X_test = None
        self._y_train = None
        self._y_test = None
        self._x_scaler = StandardScaler()
        self._y_scaler = StandardScaler()
        self._model = None
        self._is_trained = False
        self._evaluation = {}
        return self

    def set_dataset(self, path, target="price", test_size=0.2, seed=42):
        self._dataset = Dataset(path, target=target)
        self._features = self._dataset.features
        self._X_train, self._X_test, self._y_train, self._y_test = self._dataset.split(
            test_size=test_size, seed=seed
        )
        return self

    def set_data(self, X_train, y_train, features=None, X_test=None, y_test=None):
        self._X_train = X_train
        self._y_train = y_train
        self._X_test = X_test
        self._y_test = y_test
        self._features = features if features is not None else []
        return self

    def set_scalers(self, x_scaler=None, y_scaler=None):
        self._x_scaler = x_scaler if x_scaler is not None else StandardScaler()
        self._y_scaler = y_scaler if y_scaler is not None else StandardScaler()
        return self

    def set_model(self, model=None, lr=0.05, epochs=1000):
        self._model = model if model is not None else LinearRegression(lr=lr, epochs=epochs)
        self._is_trained = False
        return self

    def train(self):
        if self._X_train is None or self._y_train is None:
            raise ValueError("Les données d'entraînement doivent être configurées avant train().")
        if self._model is None:
            self.set_model()

        Xs = self._x_scaler.fit_transform(self._X_train)
        ys = self._y_scaler.fit_transform(self._y_train.reshape(-1, 1)).ravel()
        self._model.fit(Xs, ys)
        self._is_trained = True
        return self

    def evaluate(self):
        if not self._is_trained:
            raise ValueError("Le modèle doit être entraîné avant evaluate().")
        if self._X_test is None or self._y_test is None:
            raise ValueError("Les données de test sont requises pour evaluate().")

        Xs_test = self._x_scaler.transform(self._X_test)
        ys_pred = self._model.predict(Xs_test)
        y_pred = self._y_scaler.inverse_transform(ys_pred.reshape(-1, 1)).ravel()
        self._evaluation = {
            "MAE": metrics.mae(self._y_test, y_pred),
            "RMSE": metrics.rmse(self._y_test, y_pred),
            "R2": metrics.r2(self._y_test, y_pred),
        }
        return self

    def build(self):
        if self._model is None or not self._is_trained:
            raise ValueError("Le modèle doit être configuré et entraîné avant build().")

        return HousePricePredictionSystem(
            model=self._model,
            features=self._features,
            x_scaler=self._x_scaler,
            y_scaler=self._y_scaler,
            evaluation=dict(self._evaluation),
        )
