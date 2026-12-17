# Diabetes Diagnosis Prediction

Predict diabetes diagnosis from patient health data using a Decision Tree model, deployed with FastAPI and Docker.

**GitHub:** https://github.com/incrediblecaleb/diabetes-diagnosis-prediction
**Docker Hub:** https://hub.docker.com/r/cay43/diabetes-diagnosis-api
**Live Demo:** https://diabetes-diagnosis-prediction.onrender.com

---

## Overview

This project analyzes 1,500 patients to predict whether a patient has diabetes based on clinical measurements like HbA1c, glucose, BMI, blood pressure, and lifestyle factors.

The goal was not just accuracy, but **recall** — we don't want to miss a diabetic patient.

## Key Findings from EDA

- Only **81 out of 1,500 (5.4%)** patients have diabetes — dataset is highly imbalanced
- **HbA1c is the strongest signal:** Diabetic = 5.83 avg vs Non-Diabetic = 4.83 avg
- **Glucose:** Diabetic = 114.9 avg vs Non-Diabetic = 96.9 avg
- **BMI:** Diabetic = 32.7 avg (obese range) vs Non-Diabetic = 26.6 avg
- **Physical Activity:** Diabetic = 2.9 hrs/week vs Non-Diabetic = 3.7 hrs/week

## Models Tested
![Cross-Validated Recall by Model](1_cv_recall_boxplot.png)

I tested 4 models with 6-fold Stratified Cross-Validation (scoring = recall) before choosing the final one.

Baseline test results:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.96 | 0.83 | 0.416 | 0.55 |
| Decision Tree (baseline) | 0.93 | 0.37 | 0.416 | 0.39 |
| Random Forest | 0.96 | 0.90 | 0.375 | 0.53 |
| KNN | 0.95 | 0.75 | 0.125 | 0.21 |

Decision Tree was chosen and then tuned with GridSearchCV because it had the best potential for recall after tuning.

## Final Model Results

Model: `DecisionTreeClassifier` with GridSearchCV tuning (6 folds, 90 candidates, 540 fits)

| Metric | Score |
| :--- | :--- |
| Accuracy | 0.85 (85%) |
| Precision | 0.236 (23.6%) |
| Recall | 0.8125 (81.25%) |
| F1-Score | 0.366 (36.6%) |

**Interpretation:** The model catches 81% of true diabetic cases (high recall), but precision is low because the dataset is imbalanced. This is expected — in medical screening, missing a case is worse than a false alarm.

## Features Used

- Age
- Gender
- BMI
- Blood Pressure Systolic / Diastolic
- Glucose Level
- HbA1c
- Physical Activity Hours Per Week
- Family History of Diabetes (0/1)
- Smoking Status (Former / Current / Never)

Output: `0 = No Diabetes`, `1 = Yes Diabetes`

## Project Structure

```text
diabetes-diagnosis-prediction/
├── LICENSE
├── README.md
├── Dockerfile
├── app.py
├── train.py
├── requirements.txt


## Run with Docker (Easiest)

```bash
docker pull cay43/diabetes-diagnosis-api:latest
docker run -e PORT=8000 -p 8000:8000 cay43/diabetes-diagnosis-api:latest
```

Then open: http://localhost:8000

## Run Locally (Without Docker)

```bash
pip install -r requirements.txt
python train.py
uvicorn app:app --host 0.0.0.0 --port 8000
```

Then open: http://localhost:8000
API Docs: http://localhost:8000/docs

## API Usage

POST /predict

Example request:
{
  "age": 45,
  "gender": "Female",
  "bmi": 27.5,
  "blood_pressure_systolic": 120,
  "blood_pressure_diastolic": 70,
  "glucose_level": 99.5,
  "hba1c": 5.7,
  "physical_activity_hours_per_week": 3.7,
  "family_history_diabetes": 1,
  "smoking_status": "Former"
}

Example response:
{
  "predicted_diabetes_diagnosis": 0,
  "interpretation": "(0 = No and 1 = Yes)"
}

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn (Decision Tree, GridSearchCV)
- FastAPI, Uvicorn
- Matplotlib, Seaborn
- Docker, Docker Hub
- Jupyter Notebook

## Requirements

- pandas
- numpy
- scikit-learn
- fastapi
- uvicorn
- joblib
- matplotlib
- seaborn

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Author

Caleb
GitHub: https://github.com/incrediblecaleb
Docker Hub: https://hub.docker.com/r/cay43/diabetes-diagnosis-api
