# Import all the libraries we need
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings

# Suppress a common warning from Logistic Regression
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# --- PHASE 1: DATA PREPROCESSING ---
print("--- Starting Phase 1: Data Preprocessing ---")

# 1. Load Data
# We use Pandas (pd) to read your CSV file
# This assumes 'data.csv' is in the same folder as this script
try:
    df = pd.read_csv('data.csv')
except FileNotFoundError:
    print("Error: 'data.csv' not found.")
    print("Please make sure the data file is in the same folder as this Python script.")
    exit()

# 2. Explore & Clean Data
# Let's look at the first 5 rows to see what we have
print("Original Data Head:")
print(df.head())
print("\nData Info:")
df.info()

# The dataset description says 'id' is just an identifier and has no predictive value.
# The 'Unnamed: 32' column is also a common junk column in this dataset.
# We use pandas .drop() to remove them.
columns_to_drop = ['id', 'Unnamed: 32']
# We check if these columns exist before trying to drop them, to prevent errors
existing_columns_to_drop = [col for col in columns_to_drop if col in df.columns]
if existing_columns_to_drop:
    df = df.drop(columns=existing_columns_to_drop)
    print(f"\nDropped columns: {existing_columns_to_drop}")

# 3. Encode the target label
# Models need numbers, not text. We'll change 'M' (Malignant) to 1 and 'B' (Benign) to 0.
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
print("\nCleaned Data Head (diagnosis mapped to 1/0):")
print(df.head())

# 4. Prepare Data: Separate features (X) and label (y)
X = df.drop('diagnosis', axis=1)  # X is all columns EXCEPT 'diagnosis'
y = df['diagnosis']                # y is ONLY the 'diagnosis' column

# 5. Prepare Data: Split into training and testing sets
# We'll use 80% of the data for training and 20% for testing.
# 'random_state=42' ensures we get the same "random" split every time we run the script,
# which makes our results reproducible.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nData split complete:")
print(f"X_train shape: {X_train.shape} (These are our training features)")
print(f"X_test shape: {X_test.shape}   (These are our testing features)")
print(f"y_train shape: {y_train.shape} (These are our training labels)")
print(f"y_test shape: {y_test.shape}   (These are our testing labels)")
print("--- Phase 2 Complete ---")


# --- PHASE 2: MODELING ---
print("\n--- Starting Phase 2: Modeling ---")

# 1. Build Model 1 (Non-linear): Decision Tree
# We create an instance of the Decision Tree model
# 'random_state=42' is used here too for reproducibility
dt_model = DecisionTreeClassifier(random_state=42)

# Now, we train the model using our training data
dt_model.fit(X_train, y_train)
print("Model 1 (Decision Tree) trained successfully.")

# 2. Build Model 2 (Linear): Logistic Regression
# We create an instance of the Logistic Regression model
# 'random_state=42' and 'max_iter' are set for reproducibility and to ensure the model converges
lr_model = LogisticRegression(random_state=42, max_iter=10000)

# We train this model on the *same* training data
lr_model.fit(X_train, y_train)
print("Model 2 (Logistic Regression) trained successfully.")
print("--- Phase 3 Complete ---")


# --- PHASE 3: EVALUATION ---
print("\n--- Starting Phase 3: Evaluation ---")

# 1. Test Model 1: Decision Tree
# Use the trained model to make predictions on the *test* data
y_pred_dt = dt_model.predict(X_test)

# 2. Test Model 2: Logistic Regression
# Use the trained model to make predictions on the *test* data
y_pred_lr = lr_model.predict(X_test)

# 3. Compare Performance
print("\n--- Model 1: Decision Tree Results ---")
# Calculate accuracy
accuracy_dt = accuracy_score(y_test, y_pred_dt)
print(f"Accuracy: {accuracy_dt * 100:.2f}%")

# Generate and print the confusion matrix
# Note: 0 = Benign, 1 = Malignant
print("Confusion Matrix:")
cm_dt = confusion_matrix(y_test, y_pred_dt)
print(cm_dt)
print("(Rows: True Label, Cols: Predicted Label)")
print(f"True Negatives (Benign, pred Benign): {cm_dt[0][0]}")
print(f"False Positives (Benign, pred Malig): {cm_dt[0][1]}")
print(f"False Negatives (Malig, pred Benign): {cm_dt[1][0]}  <--- *** THIS IS THE DANGEROUS ERROR ***")
print(f"True Positives (Malig, pred Malig): {cm_dt[1][1]}")


print("\n--- Model 2: Logistic Regression Results ---")
# Calculate accuracy
accuracy_lr = accuracy_score(y_test, y_pred_lr)
print(f"Accuracy: {accuracy_lr * 100:.2f}%")

# Generate and print the confusion matrix
# Note: 0 = Benign, 1 = Malignant
print("Confusion Matrix:")
cm_lr = confusion_matrix(y_test, y_pred_lr)
print(cm_lr)
print("(Rows: True Label, Cols: Predicted Label)")
print(f"True Negatives (Benign, pred Benign): {cm_lr[0][0]}")
print(f"False Positives (Benign, pred Malig): {cm_lr[0][1]}")
print(f"False Negatives (Malig, pred Benign): {cm_lr[1][0]}  <--- *** THIS IS THE DANGEROUS ERROR ***")
print(f"True Positives (Malig, pred Malig): {cm_lr[1][1]}")

print("\n--- Phase 3 Complete ---")