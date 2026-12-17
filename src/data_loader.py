import pandas as pd

from sklearn.datasets import load_iris

def load_data():
    #Loading iris data
    iris=load_iris();

    #Creating a Dataframe using pandas
    df=pd.DataFrame(iris.data,columns=iris.feature_names)

    #Target column
    df["species"]=iris.target

    #convert numeric labels into specific names

    df["species_name"]=df["species"].map(dict(enumerate(iris.target_names)))

    return df

if __name__=="__main__":
    data=load_data()

    print("First five rows:")
    print(data.head())

    print("Dataset shape: ")
    print(data.shape)

    print("Species Distribution: ")
    print(data["species_name"].value_counts())
    
