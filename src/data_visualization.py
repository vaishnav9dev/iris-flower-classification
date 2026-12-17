import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_data
    
def visualize_data():
    df=load_data()

    #1.Species Distribution
    plt.figure(figsize=(7,5))

    sns.countplot(data=df,x="species_name")

    plt.title("Distribution of Iris Species")
    plt.xlabel("Species")
    plt.ylabel("Count")

    plt.tight_layout()
    plt.show()

    #2.Petal Length versus petal width

    plt.figure(figsize=(8,6))
    sns.scatterplot(data=df,x="petal length(cm)",y="petal length (cm)",hue="species_name",s=80)

    plt.title("Petal Measurments by Species")
    plt.xlabel("Petal Length (cm)")
    plt.ylabel("Petal Width (cm)")

    plt.tight_layout()
    plt.show()

    #3.Correlation heatmap
    plt.figure(figsize=(8,6))

    correlation=df.iloc[:,:4].corr()

    sns.heatmap(correlation,annot=True,cmap="coolwarm",fmt=".2f")

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.show()

if __name__=="__main__":
    visualize_data()