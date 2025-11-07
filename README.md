# Customer Churn Prediction — Case study

## Project Overview
This project predicts **telecom customer churn** using machine learning and statistical modeling.  
It covers data cleaning, exploratory data analysis (EDA), CHAID-based rule extraction, model comparison, and deployment.  

The final **Stacking + SMOTE model** achieved:  
- Accuracy: 0.843  
- ROC-AUC: 0.924  

## Tools and Libraries
Python, Pandas, NumPy, Scikit-learn, Imbalanced-learn, XGBoost, LightGBM, Matplotlib, Seaborn, Joblib  

## 📁 Repository Contents
- `data/` — cleaned dataset (`telco_churn_cleaned.csv`)  
- `notebooks/` — Jupyter notebooks for analysis and model development  
- `visuals/` — graphs (ROC, Lift, Gains, Decision Tree, Confusion Matrix)  
- `models/` — final trained model (`churn_prediction_model.pkl`)  
- `README.md` — project summary  

## Summary of Results
| Model | Accuracy | ROC-AUC |
|--------|-----------|----------|
| CHAID | 0.784 | 0.808 |
| Logistic Regression | 0.795 | 0.839 |
| Random Forest | 0.796 | 0.837 |
| **Stacking + SMOTE (Final)** | **0.843** | **0.924** |

## Deployment
The final model was exported using **Joblib**:
```python
import joblib
model = joblib.load('models/churn_prediction_model.pkl')
pred = model.predict(X_new)
