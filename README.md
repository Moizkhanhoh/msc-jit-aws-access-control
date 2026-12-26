# ML-Based Task Classification for Just-in-Time AWS S3 and EC2 Access Control

MSc project by Moiz Ahmad, UWS MSc IT with Cloud Computing.

A local synthetic simulation evaluating whether machine learning can classify natural-language task requests into AWS actions for just-in-time access control. No real AWS calls or credentials are used.

## What it does
- 256 synthetic requests across 8 actions: S3 Get/Put/Delete/List and EC2 Describe/Start/Reboot/Stop
- Compares a keyword baseline with TF-IDF + Logistic Regression
- Just-in-time checker that blocks wrong or low-confidence predictions
- Streamlit demo app
- Tests with pytest

## Key results
- Fixed split: Keyword 12.5% accuracy, TF-IDF + Logistic Regression 26.6%
- Grouped cross-validation: Keyword 75.0%, TF-IDF + Logistic Regression 45.7%
- Analysis: simple keyword rules generalised better on grouped families, while ML helped on the fixed split. The safety checker blocked most wrong predictions, showing why a human/approval gate is needed before granting cloud access.

## Run
pip install -r requirements.txt
python evaluate.py
streamlit run app.py
pytest

## Tech
Python, scikit-learn, pandas, Streamlit, pytest
