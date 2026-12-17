import pandas as pd, joblib

model = joblib.load('decision_tree_model.joblib')
cols = joblib.load('feature_columns.joblib')

# Extreme diabetic - MUST be 1
extreme = pd.DataFrame([[65, 38, 150, 95, 250, 9.5, 0, 1, 1, 0, 0]], columns=list(cols))
print('Extreme prediction:', model.predict(extreme))
print('Extreme proba:', model.predict_proba(extreme))

# Healthy - should be 0
healthy = pd.DataFrame([[25, 22, 110, 70, 85, 5.0, 7, 0, 0, 0, 1]], columns=list(cols))
print('Healthy prediction:', model.predict(healthy))
print('Healthy proba:', model.predict_proba(healthy))
print(cols)
