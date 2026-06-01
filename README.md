# Titanic Survival Prediction

## Tech Stack

* Python 3.13
* Pandas
* NumPy
* Scikit-learn
* Matplotlib

## Dataset

* Source: `titanic_train.csv`
* Target: `Survived`

## Preprocessing

* Removed columns:

  * `PassengerId`
  * `Name`
  * `Ticket`
  * `Cabin`

* Missing values:

  * `Age` → mean imputation
  * `Embarked` → most frequent value

* Encoding:

  * `Sex` → LabelEncoder
  * `Embarked` → LabelEncoder

* Scaling:

  * StandardScaler

## Data Split

```python
train_size = 0.8
random_state = 42
```

## Models

### SGDClassifier

```python
loss="hinge"
penalty="l2"
```

### SVC

```python
svm.SVC()
```

### DecisionTreeClassifier

```python
DecisionTreeClassifier()
```

## Evaluation Metrics

* Accuracy
* F1 Score
* Mean Absolute Error (MAE)
* R² Score

## Project Structure

```text
titanic-ml/
├── data/
├── src/
├── figures/
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/main.py
```
