from features import X_train, X_test, y_train, y_test
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# Initialize model
model = XGBClassifier(n_estimators=100, max_depth=3, random_state=42)

# Train model
model.fit(X_train, y_train)

# Get prediction with probabilities 
preds_prob = model.predict_proba(X_test)[:, 1]

# Also we need initialize threshold
threshold = 0.65
preds = (preds_prob >= threshold).astype(int)
accuracy_score_ = accuracy_score(y_test, preds)
classification_report_ = classification_report(y_test, preds)

print(f"Accuracy score: \n{accuracy_score_}")
print(f"Classification report: \n{classification_report_}")