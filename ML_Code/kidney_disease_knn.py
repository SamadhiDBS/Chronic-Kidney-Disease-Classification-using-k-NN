# === CHRONIC KIDNEY DISEASE CLASSIFICATION USING k-NN ===
# Machine Learning and Pattern Recognition - Assignment 1
# A/Y 2023/2024

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

print("=" * 70)
print("CHRONIC KIDNEY DISEASE CLASSIFICATION USING k-NN CLASSIFIER")
print("=" * 70)

# ============================================================================
# STEP 1: DATA LOADING AND CLEANING
# ============================================================================
print("\nSTEP 1: Loading and preprocessing dataset...")


# Load and clean ARFF file
def load_kidney_data(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()

    # Clean data formatting
    content = content.replace(" yes", "yes").replace(" no", "no")
    content = content.replace("\tyes", "yes").replace("\tno", "no")
    content = content.replace("'", "").replace('"', '')

    lines = content.split('\n')
    data_lines = []
    in_data = False

    for line in lines:
        line = line.strip()
        if line.lower() == '@data':
            in_data = True
            continue
        if in_data and line and not line.startswith('%'):
            values = [val.strip() for val in line.split(',')]
            if len(values) >= 25:
                data_lines.append(values[:25])

    return data_lines


# Load dataset
try:
    data = load_kidney_data('chronic_kidney_disease.arff')

    column_names = [
        'age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr',
        'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc', 'htn', 'dm',
        'cad', 'appet', 'pe', 'ane', 'class'
    ]

    df = pd.DataFrame(data, columns=column_names)
    df = df[df.notna().all(axis=1)]

    print(f"✓ Dataset loaded: {df.shape[0]} records, {df.shape[1] - 1} features")

except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# ============================================================================
# STEP 2: DATA PREPROCESSING
# ============================================================================
print("\nSTEP 2: Data preprocessing...")

# Clean target variable
df['class'] = df['class'].str.strip().str.lower()
df['class'] = df['class'].replace({'no': 'notckd'})
df = df[df['class'].isin(['ckd', 'notckd'])]

print(f"✓ Target classes: {df['class'].value_counts().to_dict()}")

# Handle missing values
df.replace('?', np.nan, inplace=True)

# Numerical columns
numerical_cols = ['age', 'bp', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc']
for col in numerical_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col].fillna(df[col].median(), inplace=True)

# Categorical columns
categorical_cols = ['sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Encode categorical variables
le_target = LabelEncoder()
df['class'] = le_target.fit_transform(df['class'])  # 0='notckd', 1='ckd'

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

# Ensure all data is numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col].fillna(df[col].median(), inplace=True)

print("✓ Data preprocessing completed")

# ============================================================================
# STEP 3: DIMENSIONALITY REDUCTION (PCA)
# ============================================================================
print("\nSTEP 3: Dimensionality reduction using PCA...")

# Prepare features and target
X = df.drop('class', axis=1)
y = df['class']

print(f"Original feature space: {X.shape[1]} dimensions")

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=0.95)  # Keep 95% variance
X_pca = pca.fit_transform(X_scaled)

print(f"Reduced feature space: {X_pca.shape[1]} dimensions")
print(f"Variance retained: {sum(pca.explained_variance_ratio_) * 100:.2f}%")

# Visualize PCA variance
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.bar(range(1, len(pca.explained_variance_ratio_) + 1), pca.explained_variance_ratio_ * 100)
plt.xlabel('Principal Component')
plt.ylabel('Variance Explained (%)')
plt.title('Individual Component Variance')

plt.subplot(1, 2, 2)
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance * 100, 'b-o')
plt.axhline(y=95, color='r', linestyle='--', alpha=0.7)
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Variance (%)')
plt.title('Cumulative Variance Explained')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('pca_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ PCA visualization saved as 'pca_analysis.png'")

# ============================================================================
# STEP 4: DATA SPLITTING
# ============================================================================
print("\nSTEP 4: Splitting data into training and testing sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")
print(f"Feature dimensions: {X_train.shape[1]}")

# ============================================================================
# STEP 5: k-NN CLASSIFICATION WITH VARYING k
# ============================================================================
print("\nSTEP 5: Training k-NN classifier with different k values...")

k_values = range(1, 26)
train_accuracies = []
test_accuracies = []

print("\nk Value Analysis:")
print("-" * 40)
print("k  | Train Acc | Test Acc")
print("-" * 40)

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    train_acc = knn.score(X_train, y_train)
    test_acc = knn.score(X_test, y_test)

    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)

    if k in [1, 3, 5, 7, 9, 11, 15, 20, 25]:
        print(f"{k:2d} |   {train_acc:.4f}  |  {test_acc:.4f}")

# Find optimal k
optimal_k = k_values[np.argmax(test_accuracies)]
optimal_accuracy = max(test_accuracies)

print("-" * 40)
print(f"\n✓ Optimal k value: {optimal_k} (Accuracy: {optimal_accuracy:.4f})")

# ============================================================================
# STEP 6: VISUALIZE k VS ACCURACY
# ============================================================================
print("\nSTEP 6: Visualizing effect of k parameter...")

plt.figure(figsize=(10, 6))
plt.plot(k_values, train_accuracies, 'b-', marker='o', label='Training Accuracy', linewidth=2)
plt.plot(k_values, test_accuracies, 'r-', marker='s', label='Testing Accuracy', linewidth=2)
plt.axvline(x=optimal_k, color='green', linestyle='--', label=f'Optimal k={optimal_k}', linewidth=2)
plt.xlabel('Value of k for k-NN', fontsize=12)
plt.ylabel('Classification Accuracy', fontsize=12)
plt.title('Effect of k Parameter on k-NN Classification Accuracy', fontsize=14, fontweight='bold')
plt.legend(loc='best', fontsize=11)
plt.grid(True, alpha=0.3)
plt.xticks(range(1, 26, 2))
plt.tight_layout()
plt.savefig('knn_k_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ k vs Accuracy plot saved as 'knn_k_analysis.png'")

# ============================================================================
# STEP 7: FINAL MODEL EVALUATION
# ============================================================================
print(f"\nSTEP 7: Final model evaluation (k={optimal_k})...")

# Train final model
final_knn = KNeighborsClassifier(n_neighbors=optimal_k)
final_knn.fit(X_train, y_train)

# Predictions
y_pred = final_knn.predict(X_test)
final_accuracy = accuracy_score(y_test, y_pred)

print(f"\nFinal Model Performance:")
print(f"Accuracy: {final_accuracy:.4f} ({final_accuracy * 100:.2f}%)")

# Detailed evaluation
print("\nClassification Report:")
print("-" * 60)
print(classification_report(y_test, y_pred, target_names=['Not CKD', 'CKD']))

print("Confusion Matrix:")
print("-" * 60)
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Calculate metrics
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
precision = tp / (tp + fp)
f1_score = 2 * (precision * sensitivity) / (precision + sensitivity)

print("\nPerformance Metrics:")
print(f"Sensitivity (Recall): {sensitivity:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"Precision: {precision:.4f}")
print(f"F1-Score: {f1_score:.4f}")

# ============================================================================
# STEP 8: FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\nSTEP 8: Analyzing feature importance...")

# Note: With PCA, we analyze component importance
component_importance = pd.DataFrame({
    'Component': [f'PC{i + 1}' for i in range(pca.n_components_)],
    'Variance_Explained': pca.explained_variance_ratio_,
    'Cumulative_Variance': np.cumsum(pca.explained_variance_ratio_)
})

print("\nTop Principal Components:")
print(component_importance.head(10).to_string(index=False))

# Visualize component importance
plt.figure(figsize=(10, 6))
top_n = min(10, pca.n_components_)
components = component_importance['Component'][:top_n]
variance = component_importance['Variance_Explained'][:top_n] * 100

bars = plt.barh(components, variance)
plt.xlabel('Variance Explained (%)', fontsize=12)
plt.title('Top Principal Components - Variance Contribution', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()

# Add value labels
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.5, bar.get_y() + bar.get_height() / 2,
             f'{width:.1f}%', ha='left', va='center')

plt.tight_layout()
plt.savefig('feature_importance_pca.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Feature importance visualization saved as 'feature_importance_pca.png'")

# ============================================================================
# STEP 9: SUMMARY AND SAVING RESULTS
# ============================================================================
print("\n" + "=" * 70)
print("SUMMARY OF RESULTS")
print("=" * 70)

print(f"\n1. Dataset: {df.shape[0]} patients, {X.shape[1]} original features")
print(f"2. Dimensionality Reduction: {X.shape[1]} → {X_pca.shape[1]} features (PCA)")
print(f"3. Optimal k value: {optimal_k}")
print(f"4. Classification Accuracy: {final_accuracy:.4f} ({final_accuracy * 100:.2f}%)")
print(f"5. Sensitivity (CKD detection): {sensitivity:.4f} ({sensitivity * 100:.2f}%)")
print(f"6. Specificity (Non-CKD identification): {specificity:.4f} ({specificity * 100:.2f}%)")

print("\nGenerated Files:")
print("1. pca_analysis.png - PCA variance analysis")
print("2. knn_k_analysis.png - k parameter effect on accuracy")
print("3. feature_importance_pca.png - Principal components importance")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)