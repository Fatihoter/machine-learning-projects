# SVM & Multiclass Classification

Two-part assignment covering binary classification with SVM and multiclass classification with three different models.

---

## Part 1 — Binary SVM on the Sonar Dataset

The [UCI Sonar Dataset](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) contains 208 sonar signal samples classified as either **Rock** or **Mine** (60 features each).

**Linear SVM (Baseline)**
- Standard scaler + linear kernel SVM, no tuning
- Training accuracy: 95.78% — Test accuracy: 73.81%
- Large train-test gap reveals overfitting

**Tuned SVM with GridSearchCV**
- 5-fold stratified cross-validation
- Kernels searched: linear, RBF, polynomial
- Significant improvement over baseline

---

## Part 2 — Multiclass Classification on the Dry Beans Dataset

The [UCI Dry Beans Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) contains 13,611 samples across **7 bean classes**, described by 16 geometric features.

**Multinomial Logistic Regression (from scratch)**
- Softmax + cross-entropy loss, implemented manually
- GridSearchCV for hyperparameter tuning

**Decision Tree**
- GridSearchCV over max_depth, min_samples_split, criterion
- Recursive binary splitting and Gini impurity explained in detail

**XGBoost**
- Parallel tree construction, L1/L2 regularization, gradient boosting

### Results

| Model | Test Accuracy |
|-------|--------------|
| Logistic Regression | ~89% |
| Decision Tree | ~91% |
| **XGBoost** | **~93%** |

### Key Discussion
- Overfitting risk: Decision Trees overfit easily; XGBoost regularization mitigates this
- Complexity: Logistic Regression is most interpretable; XGBoost is a black box
- When to use each: LR for interpretability, DT for explainability, XGBoost for performance

## Files

| File | Description |
|------|-------------|
| `svm_classification.ipynb` | Full notebook with both parts, analysis, and confusion matrices |
