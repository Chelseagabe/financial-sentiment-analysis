# ECO6130 Financial Sentiment Classification

This project focuses on **financial sentiment classification** using the **Financial PhraseBank** dataset.  
It compares traditional machine learning methods, large language model predictions, embedding-based classifiers, and fine-tuned transformer models for classifying financial text into **negative**, **neutral**, and **positive** sentiment.

## Project Overview

The project is organized around a progressive comparison pipeline:

1. **Traditional ML baselines**
   - BOW + Logistic Regression
   - TF-IDF + Logistic Regression
   - TF-IDF + MLP

2. **LLM-based classification**
   - DeepSeek LLM predictions were used as a reference benchmark

3. **Embedding-based models**
   - FinBERT embeddings + Logistic Regression / SVM
   - DistilBERT embeddings + Logistic Regression / SVM

4. **Transformer fine-tuning**
   - FinBERT fine-tuning
   - DistilBERT fine-tuning
   - Hyperparameter tuning with Optuna

5. **Cross-dataset evaluation**
   - Generalization test on `sentences_50agree`

This design allows the project to compare increasingly stronger representations of financial language, from sparse lexical features to domain-specific transformer models.

## Dataset

The main dataset is:

- **Financial PhraseBank** (`sentences_allagree`)

The task is a 3-class sentiment classification problem:

- negative
- neutral
- positive

A cross-dataset generalization test was also conducted on:

- `sentences_50agree`

## Main Results

### Baseline and Advanced Model Performance

| Model | Test Accuracy | Weighted F1 | Cross-dataset Accuracy |
|------|:-------------:|:-----------:|:----------------------:|
| BOW + LR | 88.08% | 87.76% | 65.61% |
| TF-IDF + LR | 82.78% | 81.85% | 62.61% |
| TF-IDF + MLP | 84.77% | 84.69% | 64.13% |
| DeepSeek LLM | 92.04% | — | — |
| FinBERT Emb + LR | 92.94% | 92.91% | 71.55% |
| FinBERT Emb + SVM | 92.05% | 91.97% | 69.21% |
| DistilBERT Emb + LR | 91.17% | 91.21% | 70.82% |
| DistilBERT Emb + SVM | 87.20% | 86.51% | 67.85% |
| **FinBERT Fine-tuned** | **97.79%** | **97.79%** | **76.16%** |
| DistilBERT Fine-tuned | 96.69% | 96.71% | 75.24% |

## Key Findings

- Traditional ML baselines already achieved strong results, especially **BOW + Logistic Regression**, which performed better than TF-IDF + LR and TF-IDF + MLP.
- The **DeepSeek LLM** outperformed all three traditional ML baselines in the earlier comparison stage.
- Using **domain-specific embeddings** significantly improved performance over lexical-feature baselines.
- **Fine-tuned FinBERT** achieved the best overall result, with **97.79% accuracy**, making it the strongest model in this project.
- In the cross-dataset setting, all models showed some performance drop, but the fine-tuned transformer models still had the best generalization ability.
- This suggests a clear progression:
  **Baseline ML → Embedding-based models → Fine-tuned transformers**.

## Discussion

This project shows that model performance improves as the representation of financial language becomes more semantically informed.

- **Traditional ML models** mainly rely on surface-level lexical patterns.
- **LLMs** are better at understanding implicit semantics, but may sometimes over-interpret borderline neutral statements.
- **Embedding-based models** offer a strong middle ground by bringing in contextual semantic features while keeping simple downstream classifiers.
- **Fine-tuned transformer models**, especially FinBERT, perform best because they are both domain-specific and task-adapted.

Another important finding is that the dataset is **class-imbalanced**, with the neutral class accounting for the majority of examples. Class balancing strategies were therefore used during training to reduce bias toward the majority class.

## Notebook Structure

The notebook is organized into several phases:

- **Phase 0**: Reproduce traditional baselines  
- **Phase 1**: Embedding-based models (FinBERT / DistilBERT + LR/SVM)  
- **Phase 2**: Transformer fine-tuning with Optuna  
- **Phase 3**: Cross-dataset evaluation on `sentences_50agree`  
- **Phase 4**: Result summary tables and visualizations  

## Future Work

Possible future extensions include:

- applying the models to financial news, earnings calls, and company disclosures
- building a hybrid workflow combining LLM reasoning with classifier-based validation
- testing robustness on larger and noisier financial sentiment datasets
- exploring multilingual financial sentiment classification
