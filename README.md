# DA5401 Assignment 6: Imputation via Regression for Missing Data

**Author:** Achyutha Munimakula PH21B004

---

## Project Overview

This project explores the impact of different data imputation techniques on the performance of a classification model. The primary objective is to handle missing data in the [UCI Credit Card Default Clients Dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) and evaluate how various imputation strategies affect the prediction of credit card payment defaults.

For this assignment, missing values were artificially introduced (Missing At Random - MAR) into the `AGE`, `BILL_AMT1`, and `PAY_AMT1` columns to simulate a real-world scenario with incomplete data.

## Methodology

Four distinct strategies were implemented to handle the missing data:

1.  **Dataset A: Simple Imputation (Median)**

    - Missing values were filled with the median of their respective columns.

2.  **Dataset B: Linear Regression Imputation**

    - A `LinearRegression` model was trained on the non-missing data to predict and fill the missing values based on other features.

3.  **Dataset C: Non-Linear Regression Imputation (KNN)**

    - A `KNeighborsRegressor` model was used to predict and fill the missing values, capturing non-linear relationships in the data.

4.  **Dataset D: Listwise Deletion (Baseline)**
    - All rows containing any missing values were removed from the dataset.

## Model Training and Evaluation

After preparing the four datasets, a `LogisticRegression` classifier was trained on each. The performance of the classifier was then evaluated on a held-out test set to determine the effectiveness of each imputation strategy.

### Results Summary

The performance of the classification model varied depending on the imputation method used:

| Imputation Strategy          | F1-Score (class 1) | Recall (class 1) |
| ---------------------------- | ------------------ | ---------------- |
| Median Imputation            | 0.347              | 0.232            |
| Linear Regression Imputation | 0.351              | 0.235            |
| KNN Regression Imputation    | 0.350              | 0.235            |
| Listwise Deletion            | 0.361              | 0.240            |

## Conclusion

While Listwise Deletion yielded a slightly higher F1-score, it came at the cost of discarding a significant portion of the dataset, which can lead to a loss of statistical power and a less generalizable model.

The regression-based imputation methods (Linear and KNN) provided a strong balance between preserving data quantity and maintaining data integrity. Conceptually, these methods are superior as they leverage existing relationships within the data to make informed predictions for missing values. Therefore, **regression-based imputation is the recommended strategy** for this scenario, as it leads to a more robust and complete dataset for the final classifier.

## How to Run

The entire analysis is contained within the `submission.ipynb` Jupyter Notebook. To reproduce the results, you can run the cells in the notebook sequentially.
