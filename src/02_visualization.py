import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

dataset = pd.read_csv("../data/titanic_train.csv")

dataset_x = dataset.drop("Survived", axis=1)
dataset_y = dataset["Survived"]

train_x, test_x, train_y, test_y = train_test_split(
    dataset_x,
    dataset_y,
    train_size=0.8,
    random_state=42
)

plt.figure()

plt.bar(
    ["not survived", "survived"],
    train_y.value_counts().sort_index()
)

plt.suptitle("Survivors")

plt.savefig("../figures/survivors-visualization.png")