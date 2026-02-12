# Sports vs Politics Text Classification  
**Course:** NLU (Natural Language Understanding)  
**Name:** Mamta Chauhan  
**Roll Number:** M25CSA018  

---

## 📌 Project Overview

This project implements a binary text classification system that categorizes documents into:

- **SPORT**
- **POLITICS**

The objective is to compare multiple machine learning techniques using TF-IDF feature representation and evaluate their performance.

---

## 📂 Dataset Description

The dataset was manually created and consists of:

| Category  | Documents |
|-----------|----------|
| Sports    | 20 |
| Politics  | 20 |
| **Total** | 40 |

The dataset is balanced to prevent classification bias.

### Sports examples contain terms like:
- goal
- match
- tournament
- team
- coach

### Politics examples contain terms like:
- government
- election
- policy
- parliament
- minister

---

## ⚙️ Preprocessing Steps

1. Lowercasing text
2. Removing English stopwords
3. TF-IDF feature extraction
4. Using **unigrams + bigrams**
5. 70% train / 30% test split

---

## 🧠 Machine Learning Models Used

Three models were implemented and compared:

1. **Multinomial Naive Bayes**
2. **Logistic Regression**
3. **Linear Support Vector Machine (SVM)**

---

## 📊 Experimental Results

| Model | Accuracy |
|--------|----------|
| Naive Bayes | 83.33% |
| Logistic Regression | 58.33% |
| Linear SVM | 83.33% |

### Observations:

- Naive Bayes and Linear SVM performed better.
- Logistic Regression underperformed due to small dataset size.
- TF-IDF with bigrams improved discriminative capability.

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies

```bash
pip install scikit-learn pandas
