# LSTM Sentiment Analysis

Sentiment classification on the **IMDB Movie Reviews** dataset using a custom LSTM built with PyTorch.

## Dataset

The [IMDB Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) contains 50,000 movie reviews (positive / negative). Training performed on a 10,000 sample subset.

---

## What's Implemented

**Word Embeddings**
- FastText embeddings for dense word representations
- Semantic clustering analysis: words like movie, film, director, actor cluster together in embedding space

**PyTorch Dataset & DataLoader**
- Custom IMDBDataset class with __len__ and __getitem__
- DataLoader for efficient mini-batch creation and shuffling

**Custom LSTM Model**
- Configurable hidden size, number of layers, dropout
- Custom forward pass with packed sequences for variable-length inputs
- Final hidden state passed to a fully-connected classification head

**Training Strategy**
- 50 epochs, batch size 50
- Model Checkpointing: best validation weights saved during training
- The model overfits past a certain epoch on 10K samples — checkpointing preserves the best generalization

---

## Key Discussion

**Limitations of LSTM networks:**
- Sequential processing prevents parallelization (unlike Transformers)
- Struggles with very long-range dependencies despite gating mechanism
- Computationally expensive compared to BERT
- Sensitive to hyperparameter choices

## Files

| File | Description |
|------|-------------|
| `lstm_sentiment_analysis.ipynb` | Full notebook: embeddings, model, training, evaluation |
