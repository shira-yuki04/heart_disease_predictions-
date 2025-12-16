import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report


df = pd.read_csv('dataset.csv')
print(df.columns)
print("Dataset loaded successfully!\n")
print(df.head())
print(df.info())
print("Descriptive statistics:\n", df.describe())
print("\nMissing values:\n", df.isnull().sum())
print("\nTarget counts:", df['target'].value_counts())
print("Target distribution:", df['target'].value_counts(normalize=True))


plt.figure(figsize=(8,6))
sns.histplot(df['age'], kde=True, bins=20)
plt.title('Distribution of Age')
plt.show()

plt.figure(figsize=(8,6))
sns.countplot(data=df, x='sex', hue='target', palette='viridis')
plt.title('Heart Disease by Gender')
plt.xticks([0,1], ['Female','Male'])
plt.show()

plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()


X = df.drop('target', axis=1)
y = df['target']

numerical_features = [
    'age', 'resting bp s', 'cholesterol', 'fasting blood sugar',
    'max heart rate', 'oldpeak'
]

categorical_features = [
    'sex', 'chest pain type', 'resting ecg',
    'exercise angina', 'ST slope'
]


numerical_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining data: {X_train.shape}")
print(f"Testing data: {X_test.shape}")


models = {
    'Logistic Regression': LogisticRegression(solver='liblinear'),
    'KNN': KNeighborsClassifier(),
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'SVM': SVC(probability=True)
}

results = {}

print("\n--- MODEL TRAINING ---")
for name, model in models.items():
    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else None

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC AUC": roc_auc
    }

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    if roc_auc: print(f"ROC AUC: {roc_auc:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {name}')
    plt.show()


print("\n--- HYPERPARAMETER TUNING (RANDOM FOREST) ---")

rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

param_grid = {
    'classifier__n_estimators': [50, 100, 200],
    'classifier__max_depth': [None, 10, 20],
    'classifier__min_samples_split': [2, 5],
    'classifier__min_samples_leaf': [1, 2]
}

grid = GridSearchCV(rf_pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1)
grid.fit(X_train, y_train)

print("Best RF Params:", grid.best_params_)
best_rf_model = grid.best_estimator_

y_pred_best = best_rf_model.predict(X_test)
y_proba_best = best_rf_model.predict_proba(X_test)[:,1]

print("\n--- BEST RANDOM FOREST METRICS ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_best):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_best):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred_best):.4f}")
print(f"ROC AUC: {roc_auc_score(y_test, y_proba_best):.4f}")


cm_best = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm_best, annot=True, fmt='d', cmap='Greens')
plt.title('Confusion Matrix — Best Random Forest')
plt.show()

'''new_person = pd.DataFrame([{
    "age": 45,
    "sex": 1,
    "chest pain type": 2,
    "resting bp s": 130,
    "cholesterol": 250,
    "fasting blood sugar": 0,
    "resting ecg": 1,
    "max heart rate": 160,
    "exercise angina": 0,
    "oldpeak": 1.5,
    "ST slope": 2
}])

prediction = best_rf_model.predict(new_person)[0]
probability = best_rf_model.predict_proba(new_person)[0][1]

print("\n--- HEART RISK PREDICTION FOR NEW PERSON ---")
print("Prediction:", "At Risk" if prediction == 1 else "Not at Risk")
print(f"Risk Probability: {probability:.2f}")'''


joblib.dump(best_rf_model, "best_model.pkl")
joblib.dump(preprocessor, "preprocessor.pkl")

print("Model and preprocessor saved!")
