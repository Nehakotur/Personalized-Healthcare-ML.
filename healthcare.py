import pandas as pd 
# 1.dataset load karein (ensure karein ki csv file aur code same foldar mein ho)
#agar aapke paas apni file hai toh uske naam yahan likhein 
try:
    data = pd. read_csv('healthcare_data.csv')
    print("---Dataset head---")
    print(data.head())

    print("\n---Data statistics---")
    print(data.describe())

except FileNotFoundError:
    print("Error:  'healthcare_data.csv' file nahi mili. please check karein.")


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

X = data.drop('Class', axis=1) 
Y = data['Class']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model=RandomForestClassifier(random_state=42)
model.fit(X_train, Y_train)

y_pred = model.predict(X_test)
print("\n---Model Accuracy---")
print(f"Accuracy score: {accuracy_score(Y_test, y_pred)}")
print("\n---Classification Report---")
print(classification_report(Y_test, y_pred))


def get_healthcare_advice(patient_data):
    # Model se prediction lein
    prediction = model.predict(patient_data)
    
    # Prediction ko sahi advice mein badlein
    # 0: Healthy, 1: Risk/Action needed
    if prediction[0] == 0:
        return "Aapka health record normal hai. Bas acchi diet aur exercise jari rakhein."
    else:
        return "Caution: Aapke reports mein kuch risk dikh raha hai. Please doctor se consult karein aur regular check-up karwayein."

# Test karne ke liye ek sample patient ka data check karte hain
sample_patient = X_test.iloc[[0]] 
print("\n--- Patient Recommendation ---")
print(get_healthcare_advice(sample_patient))