# Perceptron Learning Algorithm

Binary classification on the **UCI Raisin Dataset** using a Perceptron implemented entirely from scratch.

## Dataset

The [UCI Raisin Dataset](https://archive.ics.uci.edu/dataset/850/raisin) contains 900 samples of two raisin varieties grown in Turkey:
- **Besni (Class 0)** — 450 samples
- **Kecimen (Class 1)** — 450 samples

Each sample is described by 7 morphological features (Area, MajorAxisLength, MinorAxisLength, Eccentricity, ConvexArea, Extent, Perimeter).

## What's Implemented

### Perceptron from Scratch
- Weight and bias initialization with random state control
- Online weight update rule on misclassifications
- Configurable learning rate, epoch count, and shuffle

### Preprocessing
- Z-score standardization (required due to large scale differences between features, e.g. Area ~10000 vs. Eccentricity ~0-1)
- 80/20 stratified train-test split

### Evaluation
Custom implementations (no sklearn metrics) of:
- Accuracy, Precision, Recall, F1-Score, Confusion Matrix

**Test Accuracy: ~85%**

### Visualization & Analysis

**Feature Correlation Analysis**
- Best pair (low correlation): MinorAxisLength vs. Eccentricity -> 86.25% accuracy
- Worst pair (high correlation): highly redundant features -> poor boundary
- Average pair: moderate separability

**Decision Boundary Visualization**
The Perceptron hyperplane is plotted in 2D feature space for each selected feature pair.

**Incremental Learning**
Decision boundary visualized as data grows from 10% to 100% of the training set in 10% increments.

**Fisher's Linear Discriminant**
Projection direction computed analytically (w = S_w^-1 * (mu1 - mu0)), data projected to 1D with clear class separation.

## Key Insights

- The Perceptron converges well on this near-linearly-separable dataset
- Feature choice dramatically affects decision boundary quality
- Fisher's LD outperforms raw 2D feature selection for class separation
- Large learning rate causes weight oscillation; very small rate slows convergence

## Files

| File | Description |
|------|-------------|
| `perceptron.ipynb` | Full notebook with code, analysis, and visualizations |
