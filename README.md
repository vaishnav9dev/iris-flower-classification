# Iris Flower Classification 🌸

## Project Overview
This project implements a Machine Learning classification model to predict the species of an Iris flower based on its physical measurements.

The model uses the **K-Nearest Neighbors (KNN)** algorithm from Scikit-learn.

## Objective
Predict one of the following three Iris flower species:

- Setosa
- Versicolor
- Virginica

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset
The project uses the built-in Iris dataset provided by Scikit-learn.

It contains:
- 150 samples
- 3 flower species
- 4 input features:
  - Sepal length
  - Sepal width
  - Petal length
  - Petal width

## Machine Learning Workflow
1. Load the Iris dataset.
2. Explore and visualize the data.
3. Split the dataset into training and testing sets.
4. Apply feature scaling using StandardScaler.
5. Train a KNN classification model.
6. Evaluate performance using accuracy, precision, recall, F1-score, and confusion matrix.
7. Predict the flower species from user-provided measurements.

## Model Performance
Initial test accuracy: **93.33%**

Accuracy achieved in a later experiment: **96.67%**

*Note: Results depend on the model configuration and train-test split.*

## Installation and Execution

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/iris-flower-classification.git
```

### 2. Navigate into the project
```bash
cd iris-flower-classification
```

### 3. Create a virtual environment
```bash
python -m venv venv
```

### 4. Activate the environment (Windows)
```bash
venv\Scripts\activate
```

### 5. Install dependencies
```bash
pip install -r requirements.txt
```

### 6. Run the project
```bash
python main.py
```

Enter the four flower measurements when prompted to get a predicted species.

## Future Improvements
- Compare KNN with Logistic Regression and other classification algorithms.
- Perform hyperparameter tuning.
- Evaluate models using cross-validation.
- Improve prediction performance.

## Author
VAISHNAV

## Project Status
Completed – Beginner Machine Learning Project.
