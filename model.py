import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

df = pd.read_csv('cs_students.csv')

df_clean = df[['Age', 'Gender', 'Python', 'SQL', 'Java', 'GPA']].copy()

df_clean['Gender'] = df_clean['Gender'].map({'Male': 0, 'Female': 1})
skill_map = {'Weak': 1, 'Average': 2, 'Strong': 3}
df_clean['Python'] = df_clean['Python'].map(skill_map)
df_clean['SQL'] = df_clean['SQL'].map(skill_map)
df_clean['Java'] = df_clean['Java'].map(skill_map)

df_clean['Status_Lulus'] = np.where(df_clean['GPA'] >= 3.6, 1, 0)

df_clean = df_clean.drop('GPA', axis=1)

train_data, test_data = train_test_split(df_clean, test_size=0.2, random_state=42)

train_data.to_csv('data_training.csv', index=False)
test_data.to_csv('data_testing.csv', index=False)

df_train = pd.read_csv('data_training.csv')
X_train = df_train[['Age', 'Gender', 'Python', 'SQL', 'Java']]
y_train = df_train['Status_Lulus']

model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
model_rf.fit(X_train, y_train)

df_test = pd.read_csv('data_testing.csv')
X_test = df_test[['Age', 'Gender', 'Python', 'SQL', 'Java']]
y_test = df_test['Status_Lulus']

y_pred = model_rf.predict(X_test)

print("\n=== HASIL UJI PADA DATA TESTING ===")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.2f}")
print(f"Precision : {precision_score(y_test, y_pred, zero_division=0):.2f}")
print(f"Recall    : {recall_score(y_test, y_pred, zero_division=0):.2f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\n5. Menyimpan model AI ke dalam file 'rf_model.pkl'...")
with open('rf_model.pkl', 'wb') as file:
    pickle.dump(model_rf, file)
print("✅ SEMUA PROSES SELESAI!")