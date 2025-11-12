
# ================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics.pairwise import cosine_similarity


data = [
    [1, 45, 2.5, 0, "I", "Positive", "Positive", "Negative", "Surgery", "Good"],
    [2, 52, 3.1, 1, "II", "Positive", "Negative", "Positive", "Surgery + Chemotherapy", "Moderate"],
    [3, 60, 4.8, 3, "III", "Negative", "Negative", "Positive", "Chemotherapy", "Poor"],
    [4, 39, 2.0, 0, "I", "Positive", "Positive", "Negative", "Surgery", "Good"],
    [5, 50, 3.7, 2, "II", "Positive", "Negative", "Negative", "Radiation", "Moderate"],
    [6, 65, 5.1, 4, "IV", "Negative", "Negative", "Positive", "Chemotherapy + Radiation", "Poor"],
    [7, 42, 2.9, 1, "II", "Positive", "Positive", "Negative", "Surgery", "Good"],
    [8, 58, 4.5, 3, "III", "Negative", "Positive", "Positive", "Chemotherapy + Radiation", "Poor"],
    [9, 47, 3.3, 1, "II", "Positive", "Negative", "Negative", "Surgery + Chemotherapy", "Moderate"],
    [10, 55, 3.9, 2, "III", "Positive", "Negative", "Positive", "Chemotherapy", "Poor"],
]

columns = [
    "patient_id", "age", "tumor_size", "lymph_nodes",
    "stage", "estrogen_status", "progesterone_status", "HER2_status",
    "treatment", "prognosis"
]

df = pd.DataFrame(data, columns=columns)
print("✅ Hardcoded dataset loaded successfully!\n")
print(df, "\n")


categorical_cols = ["stage", "estrogen_status", "progesterone_status", "HER2_status", "treatment", "prognosis"]
encoders = {}
for col in categorical_cols:
    enc = LabelEncoder()
    df[col] = enc.fit_transform(df[col])
    encoders[col] = enc

X = df.drop(["patient_id", "prognosis"], axis=1)
y = df["prognosis"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(" Model Evaluation:\n")
print(classification_report(y_test, y_pred, zero_division=0))

# -----------------------------------------------
# Step 4: Predict Prognosis for New Patient (Interactive)
# -----------------------------------------------
def predict_prognosis_interactive():
    print("\nEnter new patient details for prognosis prediction:\n")
    age = float(input("Age: "))
    tumor_size = float(input("Tumor size (cm): "))
    lymph_nodes = int(input("Lymph nodes affected: "))
    stage = input("Stage (I, II, III, IV): ")
    estrogen_status = input("Estrogen Status (Positive/Negative): ")
    progesterone_status = input("Progesterone Status (Positive/Negative): ")
    her2_status = input("HER2 Status (Positive/Negative): ")
    treatment = input("Treatment (Surgery / Surgery + Chemotherapy / Chemotherapy / Radiation / Chemotherapy + Radiation): ")

    new_patient = {
        "age": age,
        "tumor_size": tumor_size,
        "lymph_nodes": lymph_nodes,
        "stage": stage,
        "estrogen_status": estrogen_status,
        "progesterone_status": progesterone_status,
        "HER2_status": her2_status,
        "treatment": treatment
    }


    df_input = pd.DataFrame([new_patient])
    for col in ["stage", "estrogen_status", "progesterone_status", "HER2_status", "treatment"]:
        df_input[col] = encoders[col].transform(df_input[col])

    # Scale input
    X_new = scaler.transform(df_input)

    # Predict prognosis
    pred = model.predict(X_new)[0]
    prognosis_label = encoders["prognosis"].inverse_transform([pred])[0]

    print(f"\n🩺 Predicted Prognosis: {prognosis_label}\n")
    return df_input, prognosis_label


similarity_matrix = cosine_similarity(X_scaled)

def recommend_similar_patients(input_df, top_n=3):
    user_scaled = scaler.transform(input_df)
    user_similarity = cosine_similarity(user_scaled, X_scaled)[0]
    similar_indices = user_similarity.argsort()[-top_n:][::-1]

    print(f"\n Top {top_n} similar patients:\n")
    for i, idx in enumerate(similar_indices, start=1):
        patient = df.iloc[idx]
        prognosis_label = encoders["prognosis"].inverse_transform([int(patient['prognosis'])])[0]
        treatment_label = encoders["treatment"].inverse_transform([int(patient['treatment'])])[0]
        print(f"{i}. Patient {int(patient['patient_id'])} → Prognosis: {prognosis_label}, "
              f"Treatment: {treatment_label}, Similarity: {user_similarity[idx]:.2f}")

if __name__ == "__main__":
    user_input, predicted = predict_prognosis_interactive()
    recommend_similar_patients(user_input)
