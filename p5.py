import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.metrics.pairwise import cosine_similarity


df = pd.read_csv("cancer_5.csv")
print("✅ Dataset Loaded Successfully!\n")
print(df.head(), "\n")


categorical_cols = [
    "stage",
    "estrogen_status",
    "progesterone_status",
    "HER2_status",
    "treatment",
    "prognosis"
]

encoders = {}
for col in categorical_cols:
    enc = LabelEncoder()
    df[col] = enc.fit_transform(df[col])
    encoders[col] = enc


X = df.drop(["patient_id", "prognosis"], axis=1)
y = df["prognosis"]

# Standardize numerical data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

print(" Model Evaluation Metrics:\n")
print(f" Accuracy : {accuracy:.4f}")
print(f" Precision: {precision:.4f}")
print(f" Recall   : {recall:.4f}")
print(f" F1 Score : {f1:.4f}\n")

print(" Detailed Classification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))


def predict_prognosis(patient_data):
    df_input = pd.DataFrame([patient_data])
    for col in ["stage", "estrogen_status", "progesterone_status", "HER2_status", "treatment"]:
        df_input[col] = encoders[col].transform(df_input[col])
    
    X_new = scaler.transform(df_input)
    pred = model.predict(X_new)[0]
    prognosis_label = encoders["prognosis"].inverse_transform([pred])[0]
    
    print(f"\n Predicted Prognosis: {prognosis_label}\n")
    return prognosis_label, X_new

# -----------------------------------------------
# Step 8: Similar Patient Recommendation
# -----------------------------------------------
similarity_matrix = cosine_similarity(X_scaled)

def recommend_similar_patients(patient_features_scaled, top_n=5):
    sim_scores = cosine_similarity(patient_features_scaled, X_scaled)[0]
    sim_indices = np.argsort(sim_scores)[::-1][1:top_n+1]
    
    print(f" Top {top_n} Similar Patients:\n")
    for i, idx in enumerate(sim_indices, start=1):
        p = df.iloc[idx]
        prognosis_label = encoders["prognosis"].inverse_transform([int(p["prognosis"])])[0]
        treatment_label = encoders["treatment"].inverse_transform([int(p["treatment"])])[0]
        stage_label = encoders["stage"].inverse_transform([int(p["stage"])])[0]
        
        print(
            f"{i}. Age: {p['age']}, Tumor Size: {p['tumor_size']} cm, "
            f"Stage: {stage_label}, Treatment: {treatment_label}, "
            f"Prognosis: {prognosis_label}, Similarity: {sim_scores[idx]:.2f}"
        )


print("\n Enter new patient details below:\n")

age = float(input("Age: "))
tumor_size = float(input("Tumor size (in cm): "))
lymph_nodes = int(input("Lymph nodes affected: "))
stage = input("Stage (I / II / III / IV): ")
estrogen_status = input("Estrogen status (Positive / Negative): ")
progesterone_status = input("Progesterone status (Positive / Negative): ")
HER2_status = input("HER2 status (Positive / Negative): ")
treatment = input("Treatment type (e.g., Surgery / Surgery + Chemotherapy / Chemotherapy): ")

new_patient = {
    "age": age,
    "tumor_size": tumor_size,
    "lymph_nodes": lymph_nodes,
    "stage": stage,
    "estrogen_status": estrogen_status,
    "progesterone_status": progesterone_status,
    "HER2_status": HER2_status,
    "treatment": treatment
}


prognosis, patient_features_scaled = predict_prognosis(new_patient)
recommend_similar_patients(patient_features_scaled)
