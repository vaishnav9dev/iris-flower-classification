
from src.model_training import train_model
from src.prediction import predict_flower


def main():

    print("=" * 45)
    print("IRIS FLOWER CLASSIFICATION SYSTEM")
    print("=" * 45)

    # Train the model
    model, scaler = train_model()

    print("\nEnter flower measurements:")

    sepal_length = float(input("Sepal length (cm): "))
    sepal_width = float(input("Sepal width (cm): "))
    petal_length = float(input("Petal length (cm): "))
    petal_width = float(input("Petal width (cm): "))

    measurements = [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]

    # Predict flower species
    result = predict_flower(
        model,
        scaler,
        measurements
    )

    print("\n" + "=" * 45)
    print("PREDICTED FLOWER SPECIES:", result.upper())
    print("=" * 45)


if __name__ == "__main__":
    main()
