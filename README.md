# Chronic Kidney Disease Classification using k-Nearest Neighbors (k-NN)

📌 **Academic Assignment Notice**  
This project was completed as part of my 2nd year Machine Learning and Pattern Recognition coursework. It demonstrates a complete end-to-end machine learning pipeline for medical diagnosis classification.

---

## 📋 Overview

This project builds a **k-Nearest Neighbors (k-NN)** model to predict Chronic Kidney Disease (CKD) using clinical patient data from the UCI Machine Learning Repository.

The model achieves:
- **Accuracy:** 98.75%
- **Sensitivity (Recall):** 100%

This means the model correctly identifies **all CKD patients**, which is critical in medical diagnosis.

---

## 🏆 Key Achievements

| Metric | Score |
|--------|-------|
| Accuracy | 98.75% |
| Sensitivity (Recall) | 100.00% |
| Specificity | 98.00% |
| Precision | 96.77% |
| F1-Score | 98.36% |

✔ Only **1 misclassification** out of 80 test samples

---

## 🎯 Problem Statement

Chronic Kidney Disease is a serious and progressive condition. Early detection is essential for proper treatment.

**Goal:** Predict whether a patient has CKD using clinical data and a simple machine learning model.

---

## 📊 Dataset

- Source: UCI Machine Learning Repository  
- Total Samples: 400  
- Features: 24  
- Target: CKD / Not CKD  

### Features include:
- Age, Blood Pressure  
- Specific Gravity, Albumin, Sugar  
- Blood Glucose, Urea, Creatinine  
- Sodium, Potassium, Hemoglobin  
- Hypertension, Diabetes Mellitus  

---

## 🔧 Methodology

### Data Preprocessing
- Handle missing values:
  - Numerical → Median
  - Categorical → Mode  
- Encode categorical variables  
- Normalize data using StandardScaler  

### Dimensionality Reduction (PCA)
- Reduced features from **24 → 20**  
- Retained **96.11% variance**  

### k-NN Model
- Distance metric: Euclidean  
- Tested k values: 1 to 25  
- Best k: **3**  
- Train-test split: 80/20  

---

## 📈 Results

### Accuracy vs k

| k | Train Accuracy | Test Accuracy |
|---|--------------|--------------|
| 1 | 100% | 96.25% |
| 3 | 98.75% | 98.75% |
| 5 | 97.81% | 97.50% |
| 7 | 97.19% | 97.50% |
| 11 | 96.88% | 97.50% |

---

### Confusion Matrix

```
                 Predicted
              Not CKD    CKD
Actual Not CKD    49       1
Actual CKD         0      30
```

---

## 🔍 Key Findings

- ✔ Perfect sensitivity (no CKD cases missed)  
- ✔ High accuracy and precision  
- ✔ Optimal k = 3  
- ✔ PCA improves efficiency without losing performance  

---

## 🚀 How to Run

### Requirements
Python 3.8+

### Install Libraries
```bash
pip install pandas numpy scikit-learn matplotlib
```

### Run the Project
```bash
python chronic_kidney_disease_classification.py
```

---

## 📸 Output

The program will:
- Load and preprocess data  
- Apply PCA  
- Train k-NN model  
- Evaluate performance  
- Display results  

---

## 💡 Clinical Importance

- Detects all CKD patients  
- Reduces misdiagnosis  
- Simple and explainable model  
- Suitable for real-time systems  

---

## 🔬 Limitations & Future Work

### Limitations
- Small dataset  
- Single data source  
- PCA reduces interpretability  

### Future Work
- Ensemble models  
- Larger datasets  
- Deep learning methods  
- Web dashboard  

---

## 🛠️ Technologies Used

- Python  
- Pandas, NumPy  
- Scikit-learn  
- Matplotlib  

---

## 📖 References

- UCI Machine Learning Repository  
- Cover & Hart (1967)  
- Scikit-learn Documentation  

---

## 👨‍💻 Author

Sithumi Samadhi - University of Kelaniya  

---

## 📄 License

For educational purposes only.

---

## ⭐ Final Note

This project demonstrates that even a simple algorithm like k-NN can achieve **highly accurate results in medical diagnosis** when combined with proper preprocessing and tuning.

If you found this useful, consider ⭐ starring the repository!
