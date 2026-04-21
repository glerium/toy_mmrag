# 真实数据 Demo 方案：基于自定义 Base URL + Qwen 模型的多模态 RAG 压缩原型

## Summary

基于你本地的 `test-00000-of-00023.parquet` 做第一版真实数据 demo，不用 `LlamaIndex`，保持纯 Python。模型通过你自定义的 OpenAI 兼容 `base_url` 调用，并固定改为：

- 页面理解模型：`qwen3.5-flash`
- embedding 模型：`qwen3-vl-embedding`

目标不变：

- 在真实多页文档图像上跑通检索、压缩、跨模态去重、prompt 组装
- 用小子集做压缩统计和案例分析
- 当前阶段不做正式 ANLS/EM，因为本地文件是 `test` split 且 `answers` 为空

## Key Changes

### 1. 数据与预处理

将 toy 合成数据替换为本地 `parquet` 读取器，默认采样 30 条样本。

每条样本保留：

- `questionId -> example_id`
- `question -> query`
- `doc_id`
- `page_ids`
- `image_1...image_20 -> 非空页面图像列表`
- `answers`、`answer_page_idx` 原样保留但本阶段不参与评测

新增页级缓存。每页通过 `qwen3.5-flash` 生成结构化理解结果：

- `ocr_text`
- `visual_summary`
- `visual_tags`
- `text_density`
- `visual_density`

缓存按 `doc_id/page_id.json` 落盘，重复运行优先命中缓存。

### 2. OpenAI 兼容接口层

新增统一 provider 封装，只支持这次需要的最小能力：

- `chat completions`
- `embeddings`

配置文件固定包含：

- `api_key`
- `base_url`
- `chat_model`
- `embedding_model`

默认值改为：

- `chat_model = qwen3.5-flash`
- `embedding_model = qwen3-vl-embedding`

实现约束固定为：

- 所有模型调用都通过统一 client
- `base_url` 完全可配置，不允许写死
- 支持 `--config path/to/config.json`
- 配置缺字段时直接报清楚
- 业务层不关心厂商，只拿统一接口结果

### 3. 真实压缩流程

主流程继续按你的论文结构实现：

- 阶段 0：docs 与 images 分开检索
- 阶段 1：粗筛 top-k
- 阶段 2：规则 + 检索反馈的问题类型判定
- 阶段 3：动态 budget 分配
- 阶段 4：docs 内贪心 MMR 压缩
- 阶段 5：images 内贪心 MMR 压缩
- 阶段 6：docs-images 跨模态去重
- 阶段 7：最终 prompt 组装

模态定义固定：

- `docs` = `ocr_text`
- `images` = `visual_summary + visual_tags + 原始页图像引用`

成本函数固定：

- `doc_cost = ocr_text token 数`
- `image_cost = 85 + visual_summary token 数`

预算分配固定：

- `text`: `0.7 / 0.3`
- `image`: `0.3 / 0.7`
- `multimodal`: `0.5 / 0.5`

### 4. 检索与 embedding 用法

`qwen3-vl-embedding` 同时承担 docs 与 images 两侧的向量化，但输入形式固定区分为两种：

- docs 检索输入：`query` 与每页 `ocr_text`
- images 检索输入：`query` 与每页 `visual_summary + visual_tags`

这版不做真正的图像向量直嵌入；图片本身先通过 `qwen3.5-flash` 解释成结构化文本，再由 `qwen3-vl-embedding` 编码。这能最大限度降低兼容风险，同时保留“视觉信息进入检索”的能力。

### 5. Demo 输出

实验入口输出两类结果：

- 总体统计：平均压缩前后成本、压缩率、平均保留 docs 页数、平均保留 images 页数
- 案例分析：至少 3 条样本，展示 query、类型判定、budget 分配、保留页、删除页原因、最终 prompt

导出文件固定为：

- `results/summary.json`
- `results/cases/*.json`
- `results/cases/*.txt`

## Public Interfaces

需要新增或改造的接口如下：

- `DatasetExample` 扩展为真实样本结构，支持页图像与原始字段
- 新增 `PageFeatures`，承载页级 `ocr_text / visual_summary / visual_tags`
- 新增统一 `OpenAICompatClient`
  - `embed(texts: list[str]) -> list[list[float]]`
  - `chat_with_image(prompt, image_bytes) -> dict`
- 新增 `load_config(config_path)`，严格校验 `base_url`、`api_key`、模型名
- 主入口拆成：
  - `prepare_real_subset(config, parquet_path, sample_size, seed)`
  - `run_real_demo(config, prepared_examples, output_dir)`

## Test Plan

实现后固定验证这些场景：

- 配置文件正确加载 `base_url`、`api_key`、`qwen3.5-flash`、`qwen3-vl-embedding`
- 使用自定义 `base_url` 时，chat 与 embedding 都走同一兼容端点
- `parquet` 中的非空图像页能被正确提取
- 页级缓存能复用，第二次运行不重复请求模型
- 文本主导、图像主导、图文联合三类问题都能分到合理 budget
- 跨模态去重不会删空有效证据
- 模型返回非预期 JSON 时会重试并记录错误
- 最终能稳定产出统计结果和案例文件

## Assumptions

- 你的自定义 `base_url` 提供 OpenAI 兼容的 `/chat/completions` 和 `/embeddings`
- 该端点接受模型名 `qwen3.5-flash` 与 `qwen3-vl-embedding`
- `qwen3-vl-embedding` 这版仅用于文本化后的 docs/images 表征，不直接处理原始图像向量
- 当前阶段仍是“真实流程 demo”，不是正式 benchmark 实验
