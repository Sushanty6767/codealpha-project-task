# Credit Scoring Model

This is a complete classification project for predicting credit risk from historical financial and credit-history data.

## Dataset Selection

- **Dataset:** Statlog (German Credit Data)
- **Official source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
- **Direct download:** `https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip`
- **Verified size:** 1,000 rows and 20 input features
- **Raw file format:** `german.data` contains 21 whitespace-separated fields: 20 predictors plus the target
- **Target:** UCI label `1 = Good` and `2 = Bad`; the code maps bad risk to `bad_risk = 1` so recall measures how many risky applicants are caught
- **Class counts:** 700 good-risk and 300 bad-risk records
- **Missing values:** None in the official dataset
- **License:** CC BY 4.0; cite Hans Hofmann (1994), UCI DOI `10.24432/C5NC77`

The dataset is suitable for this assignment because it is a well-known public binary classification problem with checking-account status, loan duration, credit history, purpose, credit amount, savings, employment, installment rate, housing, existing credits, age, and other relevant features. It also includes a documented cost matrix: approving a bad customer is considered more costly than rejecting a good customer.

The dataset does **not** include income or debt, so a true debt-to-income ratio cannot be created. Instead, the implementation creates two defensible features from available columns:

- `credit_amount_per_month`: requested credit divided by duration
- `credit_amount_per_age`: requested credit divided by age

## Run It

```bash
python -m pip install -r requirements.txt
python credit_scoring_project.py
```

The repository includes the official `data/german.data` file, so the project does not require a dataset download to run. If the file is removed, the script downloads the official UCI archive to `data/` on first run. It prints the requested inspection tables and evaluation metrics, and saves report-ready charts, a baseline comparison CSV, and the tuned model to `outputs/`.

It also runs in Google Colab. Upload `credit_scoring_project.py` and `requirements.txt`, run the installation command, and execute the script. The UCI download is performed automatically.

## What The Implementation Covers

1. **Data understanding:** head, tail, shape, columns, dtypes, summary, missing values, duplicates, and class counts.
2. **EDA:** class balance, credit-amount distribution, loan-duration boxplot, and numerical correlation heatmap.
3. **Cleaning:** raw symbolic values are preserved as categories, numeric fields are converted to integers, and invalid ratio values are safely represented as missing values for pipeline imputation if needed. The official dataset has no missing values or duplicates.
4. **Feature engineering:** only ratios based on real columns are created; income-based features are explicitly not fabricated.
5. **Preprocessing:** `ColumnTransformer` one-hot encodes categorical variables and standardizes numeric variables. The transformer is fitted only on training data through each `Pipeline`, preventing leakage.
6. **Imbalance handling:** the 700:300 class split is moderately imbalanced. All three models use `class_weight="balanced"`, which gives the minority bad-risk class more influence without leaking test data or requiring SMOTE.
7. **Models:** Logistic Regression, Decision Tree, and Random Forest.
8. **Evaluation:** accuracy, precision, recall, F1-score, ROC-AUC, classification report, confusion matrix, and ROC curves.
9. **Feature importance:** permutation importance for the Random Forest, measured using F1-score on held-out data.
10. **Tuning:** GridSearchCV tunes the strongest baseline using five-fold cross-validation and F1 scoring.
11. **Prediction:** a fully specified example customer receives a class prediction and bad-risk probability.

## How To Explain The Metrics

- **Accuracy:** overall proportion of correct predictions; it can hide minority-class mistakes.
- **Precision for bad risk:** among applicants flagged as bad, how many really are bad.
- **Recall for bad risk:** among truly bad applicants, how many the model catches. This matters because a false approval can create a loan loss.
- **F1-score:** balances precision and recall.
- **ROC-AUC:** measures ranking quality across probability thresholds.
- **False positive:** a good customer is flagged as bad, causing an avoidable rejection.
- **False negative:** a bad customer is approved, creating higher default and financial risk.

The final model is selected using F1 and recall rather than accuracy alone, then reviewed against precision, ROC-AUC, and the business cost of errors. The exact final metrics are printed by the script because they depend on the fixed train/test split and installed library version.

## Final Report Structure

Use the printed outputs and saved charts for the report sections: title, objective, problem statement, dataset description, EDA, cleaning, feature engineering, preprocessing, models, evaluation, comparison, tuning, final model, prediction example, business applications, limitations, future scope, and conclusion.

## Business Interpretation And Limitations

Banks and loan companies could use this model as a screening or risk-ranking aid, with human review and a policy threshold around it. It is not a fully reliable lending decision-maker. The dataset is old, small, and German-specific; it does not include modern financial behavior, income, debt, protected-attribute governance, or changing economic conditions. Predictions can reproduce historical bias, probability estimates may need calibration, and personal financial data requires strong privacy controls. Any real deployment would need fairness testing, monitoring, explainability, regulatory review, secure data handling, and an appeal process.

## Viva Summary

The project is a supervised binary classification problem. Categorical history fields are one-hot encoded, numeric values are scaled for Logistic Regression, and all preprocessing is placed inside pipelines to avoid data leakage. Class weights address moderate imbalance. The model comparison is not based on accuracy alone because credit decisions have asymmetric costs. The selected model should catch risky applicants while keeping unnecessary good-customer rejections acceptable.
