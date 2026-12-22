## YuvaIntern Machine Learning Winter Internship

Machine Learning Winter Internship on YuvaIntern (22 December 2026 – 19 January 2027), completed over four weekly tasks using Python, pandas, matplotlib, seaborn and scikit-learn in Google Colab.

## Dataset

The classic **Titanic passenger dataset** (891 passengers, 12 columns), loaded from a publicly accessible CSV:
https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv

The goal is to predict whether a passenger survived (`Survived`: 1 = survived, 0 = did not survive). Overall, 342 passengers (38.4%) survived.

## Week 1: Explore a Dataset

Loaded the dataset with pandas and inspected its shape (891 rows × 12 columns), column types, missing values (Cabin missing for 687 passengers, Age for 177, Embarked for 2) and basic statistics. Created four charts: age distribution by survival, survival rate by passenger class and sex, fare distribution by class, and a correlation heatmap.

Key findings: women survived far more often than men (74.2% vs 18.9%), first-class passengers survived most (63.0% vs 47.3% in second class and 24.2% in third), and passenger class and fare were the numeric columns most strongly correlated with survival.

- Notebook: `week1_explore_dataset.ipynb`
- Colab: https://colab.research.google.com/drive/1XMpsqasX-anTk3lqhp4p81QLuzAcB59k

## Week 2: Prepare the Data

Dropped unhelpful columns (`PassengerId`, `Name`, `Ticket`, and `Cabin`, which was 77% missing), filled missing `Age` values with the training-set median (28.5) and missing `Embarked` values with the mode (S), one-hot encoded `Sex` and `Embarked`, and scaled the numeric columns (`Age`, `Fare`, `SibSp`, `Parch`) with `StandardScaler`. Split the data into training and testing sets (80/20, stratified): 712 training rows and 179 testing rows, keeping a similar survival rate in both (38.3% and 38.5%).

Five most important features chosen: `Sex`, `Pclass`, `Fare`, `Age` and `SibSp`.

- Notebook: `week2_prepare_the_data.ipynb`
- Colab: https://colab.research.google.com/drive/17xkDe7A_NoMjRb8iboXjc8hRGyTiqigU

## Week 3: Train Two Models

Trained two scikit-learn models inside a preprocessing pipeline fitted only on the training data: Logistic Regression and Random Forest (300 trees). Evaluated both on the unseen test set:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 80.4% | 79.3% | 66.7% | 72.4% | 84.4% |
| Random Forest | 81.0% | 78.7% | 69.6% | 73.8% | 83.2% |

Random Forest was narrowly better overall, with higher accuracy, recall and F1-score, while Logistic Regression had slightly higher precision and ROC-AUC.

- Notebook: `week3_train_two_models.ipynb`
- Colab: https://colab.research.google.com/drive/1ssC76asb9C3UXg_og4AOeR3oXoQcBw1C

## Week 4: Improve and Present

Tried two ways to improve the Random Forest model:

1. **Hyperparameter tuning** with `GridSearchCV` (best: 500 trees, max depth 12, minimum samples per leaf 2). Test accuracy rose slightly to 81.6%, but recall and F1-score dipped slightly, so tuning did not clearly help.
2. **Feature engineering**: added `FamilySize` (SibSp + Parch + 1) and `IsAlone`. This gave the best result: **81.6% accuracy and 74.4% F1-score** on the test set, so it was chosen as the final model.

Feature importance showed that fare, age, sex and passenger class were the strongest signals for survival, matching the Week 1 exploration.

- Notebook: `week4_improve_and_present.ipynb`
- Colab: https://colab.research.google.com/drive/1tMvbGJMpFLW_SxlbeOp5aHuEMatGs44Z

## Tools Used

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, Google Colab, GitHub.
