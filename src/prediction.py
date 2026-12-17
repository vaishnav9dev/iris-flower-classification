import pandas as pd
from sklearn.datasets import load_iris
from src.data_loader import load_data


def predict_flower(model, scaler, measurements):

    # Get the correct feature names
    df = load_data()

    feature_columns = [
        column for column in df.columns
        if column not in ["species", "species_name"]
    ]

    # Convert user input into a DataFrame
    input_data = pd.DataFrame(
        [measurements],
        columns=feature_columns
    )

    # Apply the same scaling used during training
    input_scaled = scaler.transform(input_data)

    # Predict species
    prediction = model.predict(input_scaled)

    # Convert numerical prediction into species name
    iris = __import__("sklearn.datasets", fromlist=["load_iris"])
    iris_data = iris.load_iris()

    predicted_species = iris_data.target_names[prediction[0]]

    return predicted_species
