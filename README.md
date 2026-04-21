# Toy Multimodal RAG Compression

一个尽量简单的 toy 项目，用模拟数据实现分阶段的图文文档问答提示词压缩流程：

1. 初始检索
2. 粗筛 Top-K
3. 问题类型判定
4. 动态 budget 分配
5. docs 内压缩
6. images 内压缩
7. docs-images 跨模态去重
8. 最终 prompt 组装

## 运行

```powershell
python toy_mmrag/experiments/run_toy_experiment.py
```

## 输出

脚本会输出三类方法在模拟数据上的结果：

- `No Compression`
- `Docs Only Compression`
- `Full Method`

同时打印：

- toy accuracy
- 平均 prompt cost
- 平均保留 doc 数
- 平均保留 image 数

## 目录

- `data/synthetic.py`: 生成模拟多页图文文档问答数据
- `pipeline/models.py`: 数据结构定义
- `pipeline/retrieval.py`: 初始检索与粗筛
- `pipeline/classifier.py`: 问题类型判定与 budget 分配
- `pipeline/compression.py`: docs/images 内压缩与跨模态去重
- `pipeline/assemble.py`: prompt 组装与 toy 评估
- `experiments/run_toy_experiment.py`: 实验入口

## 说明

这是一个非常简化的原型：

- 不依赖真实 OCR / vision encoder
- 用关键词匹配近似检索与相关性
- 用简单成本函数近似 token / image cost
- 用“是否保留金证据”近似最终问答是否成功

它的目的不是追求真实 SOTA，而是把你的方法主线先跑通，方便后续替换成真实数据集和模型。
