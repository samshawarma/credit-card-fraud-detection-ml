# Credit Card Fraud Detection using Machine Learning

##  Project Overview
This project focuses on detecting fraudulent credit card transactions using machine learning techniques.  
The main challenge of this problem is highly imbalanced data, where fraud cases are extremely rare compared to normal transactions.

---

##  Exploratory Data Analysis (EDA)
- Loaded and explored the credit card transaction dataset
- Analyzed data shape, columns, and basic statistics
- Observed severe class imbalance in the target variable
- Visualized fraud vs non-fraud transactions using count plots

**Key Insight:**  
Fraudulent transactions are significantly fewer than legitimate transactions, making accuracy an unreliable metric for evaluation.

---

##  Tech Stack
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Imbalanced-learn
- Streamlit

---

##  Project Structure
fraud-detection-ml/--> app.py/
                   --> data/-->raw/-->creditcard.csv/
                   --> models/-->(logistic_regression_fraud.pkl/, random_forest_fraud.pkl/)
                   --> notebooks/-->(eda.ipynb/, evaluation.ipynb/)
                   --> src/-->(eda.py/, train_model.py/)
                   --> README.md
                   --> venv

---
## Project Status
- Environment Setup Completed
- Exploratory Data Analysis Completed 
- Baseline ML model training using Logistic Regression
- Class imbalance handled using SMOTE
- Model evaluation using Precision, Recall, and F1-score
- Trained model saved using joblib
- Model can be reused for prediction and deployment

---

## Model Comparison
Two models were trained and evaluated:
### Logistic Regression
- Fast and interpretable
- Good baseline model
- Lower recall for fraud class

### Random Forest
- Captures non-linear patterns
- Higher recall and F1-score for fraud detection
- Computationally expensive

### Final Choice
Random Forest was selected as the final model because detecting fraud (Recall) is more important than oveerall accuracy.


"Random Forest Training on highly imabalanced large datasets is computationally expensive, so i optimized model parameters for efficient training on limited hardware."