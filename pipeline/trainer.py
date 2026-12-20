from pipeline.builder import HousePriceModelBuilder, HousePricePredictionSystem


class Trainer:
    """Orchestre l'entraînement du pipeline via HousePriceModelBuilder."""

    def __init__(self, model=None, features=None, builder=None):
        self.model = model
        self.features = features or []
        self.builder = builder or HousePriceModelBuilder()
        self.system = None

    def train(self, X_train, y_train):
        self.system = (
            self.builder.reset()
            .set_data(X_train, y_train, features=self.features)
            .set_scalers()
            .set_model(self.model)
            .train()
            .build()
        )
        return self

    def build_from_dataset(self, data_path, target="price", test_size=0.2, seed=42, lr=0.05, epochs=1000):
        self.system = (
            self.builder.reset()
            .set_dataset(data_path, target=target, test_size=test_size, seed=seed)
            .set_scalers()
            .set_model(self.model, lr=lr, epochs=epochs)
            .train()
            .evaluate()
            .build()
        )
        self.features = self.system.features
        return self.system

    def predict(self, X):
        if self.system is None:
            raise ValueError("Le modèle doit être entraîné avant predict().")
        return self.system.predict(X)

    def save(self, path):
        if self.system is None:
            raise ValueError("Le modèle doit être entraîné avant save().")
        self.system.save(path)

    @staticmethod
    def load(path):
        return HousePricePredictionSystem.load(path)
