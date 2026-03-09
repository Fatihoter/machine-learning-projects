# CNN Image Classification

Multi-class image classification on a 15-class vegetable dataset using PyTorch.

**Classes:** Bean, Bitter Gourd, Bottle Gourd, Brinjal, Broccoli, Cabbage, Capsicum, Carrot, Cauliflower, Cucumber, Papaya, Potato, Pumpkin, Radish, Tomato

---

## Part 1 — Custom CNN from Scratch

Architecture: Input -> Conv(32) -> Conv(64) -> Conv(128) -> Conv(256) -> Conv(512) -> FC -> 15 classes

Each block: Conv2D -> BatchNorm -> ReLU -> MaxPool

| Hyperparameter | Value | Rationale |
|---|---|---|
| Optimizer | Adam | Adaptive learning rate, fast convergence |
| Loss | CrossEntropyLoss | Standard for multiclass |
| Batch Size | 64 | Balance between memory and gradient stability |
| Learning Rate | 0.001 | Safe starting point, scheduler applied |

- Validation Accuracy: **97.20%**
- **Kaggle Score: 0.962** (Top 15, with Test Time Augmentation)

---

## Part 2 — Transfer Learning

### ResNet-18: 3 Fine-tuning Experiments

| Model | Strategy | Kaggle Score |
|-------|----------|-------------|
| Model 1 | Frozen (FC only) | ~97-98% val |
| **Model 2** | **Partial fine-tune (Layer 3+4 + FC)** | **0.997** |
| Model 3 | Full fine-tune (all layers) | High but slower |

Why partial fine-tuning won: Generic low-level features from ImageNet transfer well. Only higher-level layers needed updating for vegetables.

### MobileNetV2: 2 Experiments

| Model | Strategy | Val Accuracy |
|-------|----------|-------------|
| Model 1 | Frozen base | 98.67% |
| **Model 2** | **Full fine-tune** | **100% (val)** |

**Kaggle score: 0.995** — Zero misclassifications on validation set.

### Model Comparison

| Model | Kaggle Score | Parameters | Training Time |
|-------|-------------|-----------|---------------|
| CNN from Scratch | 0.962 | ~5M | Slow |
| ResNet-18 (partial) | **0.997** | ~11M | Medium |
| MobileNetV2 (full) | 0.995 | ~3.4M | Fast |

## Files

| File | Description |
|------|-------------|
| `cnn_image_classification.ipynb` | Full notebook: custom CNN + transfer learning experiments |
