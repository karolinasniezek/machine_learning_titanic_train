import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn import svm
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics as sk_metrics
from sklearn.linear_model import SGDClassifier
from dataclasses import dataclass
from sklearn import svm, tree
from typing import Union, Any

dataset = pd.read_csv("../data/titanic_train.csv")

dataset_x = dataset.drop("Survived", axis=1)
dataset_y = dataset["Survived"]

dataset_x = dataset_x.drop(
    ["PassengerId", "Name", "Ticket", "Cabin"],
    axis=1
)

dataset_x["Age"] = dataset_x["Age"].fillna(
    dataset_x["Age"].mean()
)

dataset_x["Embarked"] = dataset_x["Embarked"].fillna(
    dataset_x["Embarked"].mode()[0]
)

encoder = LabelEncoder()

dataset_x["Sex"] = encoder.fit_transform(
    dataset_x["Sex"]
)

dataset_x["Embarked"] = encoder.fit_transform(
    dataset_x["Embarked"]
)

train_x, test_x, train_y, test_y = train_test_split(
    dataset_x,
    dataset_y,
    train_size=0.8,
    random_state=42
)

scaler = StandardScaler()

train_x = pd.DataFrame(
    scaler.fit_transform(train_x),
    columns=train_x.columns,
    index=train_x.index
)

test_x = pd.DataFrame(
    scaler.transform(test_x),
    columns=test_x.columns,
    index=test_x.index
)

model_sgd = SGDClassifier(
    loss="hinge",
    penalty="l2"
)

model_sgd.fit(train_x, train_y)

model_svc = svm.SVC()

model_svc.fit(train_x, train_y)

model_tree = DecisionTreeClassifier()

model_tree.fit(train_x, train_y)


pred_sgd = model_sgd.predict(test_x)
pred_svc = model_svc.predict(test_x)
pred_tree = model_tree.predict(test_x)

@dataclass
class Metric:
    model: Union[SGDClassifier, svm.SVC, tree.DecisionTreeClassifier]
    accuracy: Any
    f1: Any
    mean_abs_error: Any
    r2: Any

metrics = {key: None for key in ["SGDClassifier", "SVC", "DecisionTreeClassifier"]}

metrics["SGDClassifier"] = Metric(
    model=model_sgd,
    accuracy=sk_metrics.accuracy_score(test_y, pred_sgd),
    f1=sk_metrics.f1_score(test_y, pred_sgd),
    mean_abs_error=sk_metrics.mean_absolute_error(test_y, pred_sgd),
    r2=sk_metrics.r2_score(test_y, pred_sgd)
)

metrics["SVC"] = Metric(
    model=model_svc,
    accuracy=sk_metrics.accuracy_score(test_y, pred_svc),
    f1=sk_metrics.f1_score(test_y, pred_svc),
    mean_abs_error=sk_metrics.mean_absolute_error(test_y, pred_svc),
    r2=sk_metrics.r2_score(test_y, pred_svc)
)

metrics["DecisionTreeClassifier"] = Metric(
    model=model_tree,
    accuracy=sk_metrics.accuracy_score(test_y, pred_tree),
    f1=sk_metrics.f1_score(test_y, pred_tree),
    mean_abs_error=sk_metrics.mean_absolute_error(test_y, pred_tree),
    r2=sk_metrics.r2_score(test_y, pred_tree)
)