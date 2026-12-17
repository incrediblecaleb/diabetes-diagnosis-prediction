import pandas as pd
import joblib


from sklearn.tree import DecisionTreeClassifier

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split,StratifiedKFold, cross_val_score,GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

df= pd.read_csv("health_classification_diabetes.csv")
df = df.drop("patient_id", axis = 1)

le = LabelEncoder()
df["gender_enc"] = le.fit_transform(df["gender"])

df_enc = pd.get_dummies(df, columns = ["smoking_status"], drop_first = True)

df_enc.drop("gender", axis = 1, inplace = True)

# X = df_enc.drop("diabetes_diagnosis", axis = 1)
# feature_columns = X.columns

# y = df_enc["diabetes_diagnosis"]
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, stratify = y, random_state = 34)

# param_grid = {
#    "class_weight": ["balanced"] ,
#     "max_depth": [3,4,5,6, None],
#     "min_samples_leaf" : [5,10,15],
#     "min_samples_split" :[10, 20 ,30,],
#     "criterion": ["gini","entropy"]
# }

# model = DecisionTreeClassifier(random_state = 3)

# kf = StratifiedKFold(n_splits = 6, shuffle = True, random_state = 21)

# grid_search = GridSearchCV(estimator = model, param_grid = param_grid, cv = kf, scoring = "recall",verbose = 1, n_jobs = -1)
# grid_search.fit(X_train, y_train)

# best_params = grid_search.best_params_
# best_score = grid_search.best_score_

# final_model = DecisionTreeClassifier(**best_params)
# final_model.fit(X_train, y_train)

# y_pred = final_model.predict(X_test)

# acc = accuracy_score(y_test, y_pred)
# prec = precision_score(y_test, y_pred)
# rec = recall_score(y_test, y_pred)
# f1 = f1_score(y_test, y_pred)

# print(f"Accuracy: {acc} Precision: {prec} Recall: {rec} F1: {f1}")
# #joblib.dump(le, "gender_encoder.joblib")
# #joblib.dump(final_model, "decision_tree_model.joblib")
# #joblib.dump(feature_columns, "feature_columns.joblib")
print(df_enc.columns)
