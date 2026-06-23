import pandas as pd

# Load dataset
data = pd.read_csv("train.csv")

# Remove unnecessary columns
data = data.drop(['ID','Customer_ID','Name','SSN'], axis=1)

# Fill missing values
data = data.ffill()
#print(data.head())
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
for col in data.columns:
    data[col] = le.fit_transform(data[col].astype(str))

print(data.head())
X = data.drop("Credit_Score", axis=1)

y = data["Credit_Score"]

print(X.shape)
print(y.shape)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)
from sklearn.ensemble import RandomForestClassifier

# Create the model
model = RandomForestClassifier(random_state=42)

# Train the model
print(X_train.dtypes)
print(X_train.head())
model.fit(X_train, y_train)

print("Model trained successfully!")
# Make predictions
y_pred = model.predict(X_test)

print("First 10 Predictions:")
print(y_pred[:10])
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy =", accuracy)
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

print("Precision =", precision_score(y_test, y_pred, average='weighted'))
print("Recall =", recall_score(y_test, y_pred, average='weighted'))
print("F1 Score =", f1_score(y_test, y_pred, average='weighted'))
from sklearn.metrics import roc_auc_score

y_prob = model.predict_proba(X_test)

roc = roc_auc_score(y_test, y_prob, multi_class='ovr')

print("ROC-AUC =", roc)