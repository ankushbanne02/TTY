import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score, confusion_matrix
import joblib
import numpy as np

# Load dataset
data = pd.read_csv('crop_data.csv')


disease_features = ['soil_moisture', 'temperature', 'humidity', 'rainfall', 'leaf_discoloration', 'spots_on_leaves']
X_disease = data[disease_features]
y_disease = data['disease']

le = LabelEncoder()
y_disease_encoded = le.fit_transform(y_disease)

X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_disease, y_disease_encoded, test_size=0.2, random_state=42)

scaler_d = StandardScaler()
X_train_d = scaler_d.fit_transform(X_train_d)
X_test_d = scaler_d.transform(X_test_d)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_d, y_train_d)
y_pred_d = clf.predict(X_test_d)

print("=== Disease Detection ===")
print("Accuracy:", accuracy_score(y_test_d, y_pred_d))
print(classification_report(y_test_d, y_pred_d, target_names=le.classes_))

# Confusion Matrix
cm = confusion_matrix(y_test_d, y_pred_d)
print("Confusion Matrix:\n", cm)


X_yield = data[disease_features]
y_yield = data['yield']

X_train_y, X_test_y, y_train_y, y_test_y = train_test_split(X_yield, y_yield, test_size=0.2, random_state=42)

scaler_y = StandardScaler()
X_train_y = scaler_y.fit_transform(X_train_y)
X_test_y = scaler_y.transform(X_test_y)

regressor = RandomForestRegressor(n_estimators=100, random_state=42)
regressor.fit(X_train_y, y_train_y)
y_pred_y = regressor.predict(X_test_y)

print("=== Yield Prediction ===")
print("Mean Squared Error:", mean_squared_error(y_test_y, y_pred_y))
print("R2 Score:", r2_score(y_test_y, y_pred_y))

# ----------------------------
# User Input for Prediction
# ----------------------------
print("\nEnter crop feature values to get prediction:")

soil_moisture = float(input("Soil Moisture (%): "))
temperature = float(input("Temperature (°C): "))
humidity = float(input("Humidity (%): "))
rainfall = float(input("Rainfall (mm): "))
leaf_discoloration = float(input("Leaf Discoloration Score (0-5): "))
spots_on_leaves = float(input("Spots on Leaves Score (0-10): "))

input_data = np.array([[soil_moisture, temperature, humidity, rainfall, leaf_discoloration, spots_on_leaves]])

# Disease prediction
input_scaled_d = scaler_d.transform(input_data)
disease_pred_encoded = clf.predict(input_scaled_d)
disease_pred = le.inverse_transform(disease_pred_encoded)[0]

# Yield prediction
input_scaled_y = scaler_y.transform(input_data)
yield_pred = regressor.predict(input_scaled_y)[0]

# Generate recommendations
recommendation = []
if disease_pred != 'healthy':
    recommendation.append(f"Detected disease: {disease_pred}. Apply proper treatment or pesticide.")
else:
    recommendation.append("Crop is healthy. Continue regular monitoring.")

if yield_pred < 2000:
    recommendation.append(f"Predicted yield is low ({yield_pred:.2f} kg/ha). Consider improving irrigation, fertilization, or soil quality.")
else:
    recommendation.append(f"Predicted yield is good ({yield_pred:.2f} kg/ha). Maintain current practices.")

# Display results
print("\n=== Crop Status ===")
print("Disease Prediction:", disease_pred)
print("Yield Prediction:", round(yield_pred, 2))
print("\n=== Recommendations ===")

for rec in recommendation:
    print("-", rec)
