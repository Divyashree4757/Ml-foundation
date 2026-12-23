# Machine Learning Foundations

My hands-on work learning the Python data science and machine learning stack. The highlight is an end-to-end heart disease classification project.

## Featured project: heart disease prediction

**Folder:** [`heart-disease-project/`](heart-disease-project/)

This project predicts whether a patient has heart disease from 13 clinical measurements, using the UCI heart disease dataset (303 patients).

| Model | Test accuracy |
| --- | --- |
| K-Nearest Neighbours (best k) | 75.4% |
| Random Forest (tuned with RandomizedSearchCV) | 86.9% |
| **Logistic Regression (tuned with GridSearchCV)** | **88.5%** |

Here's how the final Logistic Regression model scored with 5-fold cross-validation:

| Metric | Score |
| --- | --- |
| Accuracy | 84.8% |
| Precision | 82.2% |
| Recall | 92.7% |
| F1 score | 87.1% |

The notebook goes through the full workflow: exploratory data analysis, comparing models, tuning hyperparameters, and evaluating the results with a ROC curve, AUC, a confusion matrix and a classification report. It ends with feature importance.

## Learning notebooks

| Notebook | What I practised |
| --- | --- |
| `introduction to numpy.ipynb` | Arrays, shapes, indexing, random numbers, aggregation, reshaping, dot products, images as arrays |
| `introduction to pandas.ipynb` | Series and DataFrames, CSV input and output, `loc`/`iloc`, filtering, `groupby`, `crosstab`, missing data, adding and removing columns |
| `introduction to matplotlib.ipynb` | Line, scatter, bar and histogram plots, subplots, plotting from pandas, styles |
| `introduction- with -scikit learn.ipynb` | Full scikit-learn workflow: train/test split, `OneHotEncoder`, imputers, classification and regression models, metrics, `RandomizedSearchCV` and `GridSearchCV`, saving models with `pickle` and `joblib` |
| `example-notebook-1.ipynb` | First Jupyter notebook |

## Datasets

- `car-sales*.csv`: small car sales datasets used for practice
- `heart-disease.csv`: the UCI heart disease dataset
- California housing data, loaded with `sklearn.datasets.fetch_california_housing`

## How to run

```bash
git clone https://github.com/Divyashree4757/Ml-foundation.git
cd Ml-foundation
python -m venv env
source env/bin/activate        # On Windows: env\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

## Tools

Python, NumPy, pandas, Matplotlib, seaborn, scikit-learn, Jupyter
