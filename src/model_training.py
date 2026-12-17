#KNN K-Nearest Neighbours

#finding the K closest ones based on their measurments
#if K=5 4nearest Setosa 1 nearest Versicolor

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix)
from sklearn.model_selection import cross_val_score
from src.data_loader import load_data


def train_model():
    #1.Load dataset
    df=load_data()

    #2.Seperate features
    X=df.drop(columns=["species","species_name"])

    y=df["species"]

    #3.Split dataset
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

    #4.Feature scaling
    scaler=StandardScaler()

    X_train_scaled=scaler.fit_transform(X_train)
    X_test_scaled=scaler.transform(X_test)

    #5:Create KNN model
    model=KNeighborsClassifier(n_neighbors=9)

    #6.Trainmodel
    model.fit(X_train_scaled,y_train)

    #7 Make Predictions
    y_pred=model.predict(X_test_scaled)

    #8 Evaluate model
    accuracy=accuracy_score(y_test,y_pred)

    print("Model accuracy:",accuracy)

    print("\nClassification Report: ")
    print(classification_report(y_test,y_pred,target_names=["Setosa","Versicolor","Virginica",]))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test,y_pred))

    scores = cross_val_score(
        model,
        scaler.fit_transform(X),
        y,
        cv=5
    )

    print("Cross-validation scores:", scores)
    print("Average CV accuracy:", scores.mean())

    return model,scaler

if __name__=="__main__":
    train_model()