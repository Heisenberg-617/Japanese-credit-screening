# Credit Risk Scoring
**Author:** Reda Baddy  
**Goal:** Predict whether a loan applicant will default

---

## Overview
This project builds a machine learning model to predict if a loan applicant is likely to default. By implementing a reliable credit risk scoring system, financial institutions can reduce default rates, make better lending decisions, and minimize financial losses.

---

## Dataset
The dataset used is the **Japanese Credit Screening dataset**, which includes demographic, financial, and behavioral information about loan applicants. It contains numerical and categorical variables, with some missing values. Proper preprocessing is required to ensure accurate predictions.

---

## Data Preprocessing
Key preprocessing steps:

1. **Handling missing values**  
   - Numerical features: Imputed with median values.  
   - Categorical features: Imputed with the most frequent value.

2. **Encoding categorical data**  
   - Binary categorical features were one-hot encoded.  
   - Multi-class categorical features were one-hot encoded with unknown handling.

3. **Encoding the target**  
   - Target variable (`+` or `-`) mapped to 1/0.

4. **Feature scaling**  
   - Continuous features were standardized to improve model convergence.

---

## Modeling
We used **XGBoost**, a powerful ensemble learning algorithm, for classification. Hyperparameters were tuned using **GridSearchCV** to optimize performance while avoiding overfitting.

Key hyperparameters:  
- `max_depth = 9`  
- `min_child_weight = 2.05`  
- `colsample_bytree = 0.63`  
- `subsample = 0.46`  
- `learning_rate = 0.1`  
- `n_estimators = 250`  

The model was trained on 80% of the data and tested on the remaining 20%.

---

## Evaluation
- **Accuracy:** ~89%  
- **Confusion Matrix:** Shows high true positive and true negative rates.  
- **Cross-validation:** 10-fold CV confirms consistency and low variance.  
- **ROC Curve:** AUC close to 1, demonstrating strong discriminatory power.  
- **Feature Importance:** Highlights the most influential applicant characteristics.

---

## Key Insights
- Random subsampling (`subsample=0.46`) and feature subsampling (`colsample_bytree=0.63`) improve generalization and reduce overfitting.  
- Important features help explain which applicant attributes drive loan default risk.  
- XGBoost effectively balances predictive accuracy with interpretability for financial applications.

---

## How to Use
1. Clone the repository.  
2. Install dependencies: `pip install numpy pandas scikit-learn xgboost matplotlib joblib`  
3. Run the notebook to reproduce preprocessing, training, evaluation, and visualization.  
4. The trained model is saved as `xgb_model.pkl` and can be loaded with `joblib.load` for predictions on new applicants.

---

## Conclusion
This project demonstrates the application of machine learning to credit risk scoring. The model provides accurate predictions, insights into key risk factors, and a foundation for deployment in real-world financial systems.
