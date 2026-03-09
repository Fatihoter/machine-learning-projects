# Machine Learning Projects

A series of machine learning projects covering fundamental and advanced algorithms — from classic linear classifiers to deep learning architectures.

## Projects

### [1. Perceptron Learning Algorithm](./assignment1-perceptron/)
Binary classification on the **UCI Raisin Dataset** (900 samples, 7 features, 2 classes: Besni / Kecimen).
- Perceptron implemented from scratch (no scikit-learn)
- Z-score standardization, custom metrics (accuracy, precision, recall, F1)
- Decision boundary visualization, Fisher's Linear Discriminant, incremental learning
- **Test accuracy: ~85%**

### [2. SVM & Multiclass Classification](./assignment2-svm/)
**Part 1 — Binary SVM on Sonar Dataset**
- Linear SVM baseline vs. tuned SVM with GridSearchCV + 5-fold cross-validation
- Kernels: linear, RBF, polynomial

**Part 2 — Multiclass Classification on Dry Beans Dataset**
- Multinomial Logistic Regression (from scratch), Decision Tree, XGBoost
- **Best accuracy: ~93% (XGBoost)**

### [3. CNN Image Classification](./assignment3-cnn/)
15-class vegetable image classification using PyTorch.
- Custom 5-block CNN from scratch — **Kaggle score: 0.962**
- Transfer learning with ResNet-18 and MobileNetV2 — **Best Kaggle score: 0.997**

### [4. LSTM Sentiment Analysis](./assignment4-lstm/)
Sentiment classification on **IMDB Movie Reviews** using a custom LSTM.
- FastText embeddings, custom PyTorch Dataset/DataLoader
- Model checkpointing, Kaggle submission

## Tech Stack
- **Deep Learning:** PyTorch
- **Classical ML:** Scikit-learn, XGBoost
- **Data:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn

## Author
**Fatih Öter** — Computer Engineering, Hacettepe University
