import os
from core.linear_regression import LinearRegression
from pipeline.builder import HousePriceModelBuilder

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    data_path = os.path.join(ROOT, "data", "house_data.csv")
    save_path = os.path.join(ROOT, "models", "best_model.pkl")

    # Construction étape par étape du système via le Design Pattern Builder
    system = (
        HousePriceModelBuilder()
        .set_dataset(data_path, target="price")
        .set_scalers()
        .set_model(LinearRegression(lr=0.05, epochs=1000))
        .train()
        .evaluate()
        .build()
    )

    res = system.evaluation
    print(f"Régression linéaire   MAE={res['MAE']:.0f}  RMSE={res['RMSE']:.0f}  R2={res['R2']:.4f}")

    system.save(save_path)
    print(f"\nModèle sauvegardé dans {save_path}")


if __name__ == "__main__":
    main()
