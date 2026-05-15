# ECO6130 Financial Sentiment Classification — 补充报告说明

## 项目概况

本项目在 `refer/ECO6130 report初版0501/` 的初版报告基础上，根据老师反馈做了以下改进：

1. **Embedding 模型** — 用 FinBERT / DistilBERT 提取句向量，接传统分类器 (LR, SVM)
2. **Transformer 微调** — 用 Optuna 搜索超参后微调 FinBERT 和 DistilBERT
3. **跨数据集测试** — 在 `sentences_50agree` 子集上测试所有模型的泛化能力

所有改进代码在 `untitled.ipynb` 中，分 Phase 0-4 组织。

## 最终结果速查

| Model | Test Accuracy | Weighted F1 | Cross-dataset Acc |
|-------|:---:|:---:|:---:|
| BOW + LR (baseline) | 88.08% | 87.76% | 65.61% |
| TF-IDF + LR | 82.78% | 81.85% | 62.61% |
| TF-IDF + MLP | 84.77% | 84.69% | 64.13% |
| DeepSeek LLM (引用) | 92.04% | — | — |
| FinBERT Emb + LR | 92.94% | 92.91% | 71.55% |
| FinBERT Emb + SVM | 92.05% | 91.97% | 69.21% |
| DistilBERT Emb + LR | 91.17% | 91.21% | 70.82% |
| DistilBERT Emb + SVM | 87.20% | 86.51% | 67.85% |
| **FinBERT Fine-tuned** | **97.79%** | **97.79%** | **76.16%** |
| DistilBERT Fine-tuned | 96.69% | 96.71% | 75.24% |

## Notebook 结构 → 报告章节对应

| Notebook 阶段 | 内容 | 报告中写到哪里 |
|---|---|---|
| Phase 0 | 复现 BOW+LR, TF-IDF+LR, TF-IDF+MLP 基线 | 与初版报告一致，无需修改 |
| Phase 1 | FinBERT/DistilBERT embedding + LR/SVM | 新增 "Embedding-based Models" 小节 |
| Phase 2 | FinBERT/DistilBERT 微调 (Optuna 超参搜索) | 新增 "Transformer Fine-tuning" 小节 (核心改进) |
| Phase 3 | 跨数据集 (`sentences_50agree`) 泛化测试 | 新增 "Cross-dataset Evaluation" 小节 |
| Phase 4 | 汇总对比表 + 可视化图表 | 更新 "Results" 和 "Discussion" 章节 |

## 写报告时的要点提示

1. **核心叙事线**: Baseline (BOW/TF-IDF) → Embedding → Fine-tuning，三个层次逐步提升
2. **微调是最大亮点**: FinBERT Fine-tuned 达到 97.79% accuracy，远超 DeepSeek LLM 的 92.04%
3. **跨数据集说明**: 所有模型在 `sentences_50agree` 上准确率下降明显（50% annotator agreement 标签噪声更大），但 Fine-tuned 模型仍保持最佳泛化能力
4. **类别不平衡**: 数据集 neutral 占 61%，用了 `compute_class_weight("balanced")` 处理；可以用 Macro F1 图说明效果
5. **Optuna 超参搜索**: 搜了 8 trials，最终 FinBERT best params: `lr=1.95e-5, epochs=5, batch_size=8, max_length=64, warmup_ratio=0.14`
6. **DeepSeek LLM 结果**: 直接引用初版报告数据 (92.04%)，因为没有 API，没有重跑
