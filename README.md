# eval-first-rag · 检索评测优先的 RAG 基准

Evaluation-first RAG：为一个既有多源检索方案（RRF 融合）构建一套**可复现的评测框架**，
先用数字回答「检索到底好不好、差在哪」，再谈调优。不交付又一个 RAG demo，而交付**怎么证明 RAG 有效**的工程资产。

面向 AI 应用实习岗，可作为简历项目：覆盖 MCP/Agent 生态常见考点 —— 检索评测、RRF 融合、
失败归因、faithfulness 校验、precomputed embedding 缓存、可复现实验。

---

## 要解决的问题

主流 RAG 简历项目普遍只证明「能答」：手搭一个检索 + LLM，贴几张问答截图。
面试官追问「检索质量怎么量化」「为什么这么调」「失败长什么样」就答不上来。

本项目的回答是 **evaluation-first**：把检索质量拆成可比较、可归因、可复现的指标闭环，
用一组固定评测集 + 固定检索策略对比跑出数字，并逐条分析失败 root cause。

## 核心思路

```
构建评测集(eval_set) → 统一检索接口(retrieval) → 多策略对比(metrics)
        ↑                                              ↓
        └──────── 失败归因(audit) ←── 忠实性校验(faithfulness) ──┘
```

## 特性

- **评测集系统化**：两层构造
  - 程序化 known-item retrieval（KIR）：从真实目录采样 `easy`（精确名）/ `medium`（属性+核心词改写）查询，gold 为唯一 product_id
  - 手工 curated `hard`：政策、跨源(AND)、易混淆、噪字查询，gold 为相关集
  - 固定 seed（默认 42），完全可复现
- **统一检索策略**（同语料公平对比）：`single`（针对性单源）/ `plain`（多源拼接 keep-first）/ `rrf`（Reciprocal Rank Fusion）
- **指标**：Hit@k、Recall@k、Precision@k、MRR、nDCG@k，按难度与查询类型分层
- **失败归因**：区分 `recall_failure`（检索缺口，融合无法救）与 `ranking_failure`（排序/融合问题），附可操作建议
- **忠实性校验**（可选）：本地 LLM 生成回答 + judge 标注 grounded/partially/ungrounded，磁盘缓存可复现
- **零环境依赖**：只读预计算 embedding 缓存（`numpy` 内存余弦扫描），无需 Chroma 常驻；仅查询编码走本地 Ollama

## 目录结构

```
eval-first-rag/
├── config.py               # 全局配置（数据路径 / 参数 / 随机种子）
├── data/eval_set.json      # 构建生成的评测集（gitignore）
├── src/
│   ├── store.py            # 预计算 embedding 缓存加载 + 内存余弦检索
│   ├── eval_set.py         # 评测集构建 + 相关性判定（product_id / terms / cross-AND）
│   ├── retrieval.py        # 统一检索策略：single / plain / rrf
│   ├── metrics.py          # Hit / Recall / Precision / MRR / nDCG（含 cross 覆盖）
│   ├── audit.py            # 失败归因（recall vs ranking + 建议）
│   ├── ollama.py           # 本地 Ollama embed / generate 客户端
│   └── faithfulness.py     # groundedness judge + 磁盘缓存
├── scripts/
│   ├── build_eval_set.py   # 生成评测集
│   ├── run_benchmark.py    # 主入口 → outputs/report.md + benchmark.json
│   ├── report_failures.py  # → outputs/failures.md（失败清单 + 建议分组）
│   └── run_faithfulness.py # → outputs/faithfulness.json（忠实性分布）
├── outputs/                # 运行产物（gitignore）
└── tests/test_smoke.py     # 指标/归因数学单测（无网络）
```

## 快速开始

```bash
# 1) 依赖（已随 read-only 数据缓存放好后需要做的）
pip install numpy requests pytest

# 2) 冒烟测试（纯数学，离线）
python tests/test_smoke.py

# 3) 构建评测集 + 跑完整 benchmark（需要本机 Ollama 提供 nomic-embed-text 编码查询）
python scripts/run_benchmark.py

# 4) 失败深度分析
python scripts/report_failures.py

# 5) 忠实性校验（可选，qwen2.5 生成 + judge；--limit 控制规模）
python scripts/run_faithfulness.py --limit 30
```

> 数据来源：复用 `../ecommerce-retail-rag-mcp/scripts/` 下的**纯数据文件**
> （`embeddings_cache.npy` / `embedding_index.json` / `catalog.jsonl`），只取其数据、不取其代码。
> 通过 `EMBED_CACHE_DIR` 环境变量覆盖；不依赖 Chroma 常驻服务。

### 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `EMBED_CACHE_DIR` | 自动探测 ecommerce scripts/ | 预计算缓存目录 |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | 查询编码 / 生成 judge |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | 查询编码模型 |
| `OLLAMA_GENERATE_MODEL` | `qwen2.5:3b` | faithfulness 生成模型 |
| `EVAL_SEED` | `42` | 评测集随机种子（可复现） |
| `EVAL_N_SAMPLE_EASY/MEDIUM` | `300/200` | KIR 采样规模 |

## 评测集设计（为什么可信）

相关性三套 gold 模式，对应三种经典检索评测任务：

1. **`product_id`（known-item retrieval）**：query 精确/改写指向唯一 ground-truth 产品，测「能否定位已知目标」。
2. **`terms`（多相关）**：政策类查询，相关文档为一组（如所有退货政策），测可排多相关的 Recall/Precision/NDCG。
3. **`cross`（AND 覆盖）**：跨源查询，须**同时覆盖**政策源与产品源才算命中——单源无法满足，
   多源融合的必要性由此被量化。

难度分层 `easy → medium → hard`，用于观察「检索在哪个难度开始崩塌」。

## 一次真实运行的结果（seed=42, 517 查询）

### 总体对比

| 策略 | hit@1 | hit@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| single（单源） | 77.2% | 91.9% | 0.832 | 0.862 |
| plain（拼接） | 76.2% | 90.9% | 0.822 | 0.853 |
| **rrf（融合）** | 76.2% | 89.0% | 0.804 | 0.825 |

### 按查询类型（最能说明问题的拆分）

| type | single | plain | rrf |
|---|---|---|---|
| catalog（目录定位, n=506） | **92.7% hit@5** | 92.7% | 88.7% |
| policy（政策, n=6） | 100% | 16.7% | 100% |
| **cross（跨源 AND, n=5）** | **0%** | **0%** | **100% hit@5** |

### 失败归因

- `rrf` 在 plain 丢掉的查询上 `rescues=5 / loses=0`——多源相关场景，融合能把被首源挤压的政策文档救回。
- `both_fail=37`，即 plain 与 rrf 都无法命中的「真正检索缺口」，指向 embedding/分段/同义词，而非融合。
- 大量 `ranking_failure`（检索到了 gold 但在 top-1 之外）提示：当前 index 粒度下精确配料有挑战。

## 结论与工程发现（可写进面试/简历的要点）

1. **单源 vs 多源要分场景**：纯目录已知项检索，`single`（针对性单源）最优；含政策/跨源时，`single`/`plain`
   会因首源占满而丢政策，只有 `rrf` 能同时满足多源（cross 从 0% → 100%）。
2. **RRF 的「小源偏袒」是真实代价**：policies 仅 8 条，任何查询都会把它排进源内高 rank，
   融合后对纯目录查询形成噪声，使 rrf 的 hit@5 略低于 single → 可做源权重 / 查询分类降级。
3. **失败归因把问题分层**：区分「融合能救的排序问题」与「融合救不了的检索缺口」，
   后者才是值得投入的优化点——这正是 evaluation-first 的价值。

## 后续演进空间（二次开发切入点）

- 按查询类型做**混合路由**（目录查询走单源快速路径，跨源查询走 RRF），量化端到端收益
- 源权重 / score-based 融合（缓解小源偏袒），回归对比
- 加入 keyword(BM25) 与 vector 的混合召回（同语料双信号 RRF）
- faithfulness 接入 Langfuse 可观测，记录 judge 分布与检索质量联动

## 测试

`tests/test_smoke.py` 覆盖指标数学与归因边界（hit/MRR/recall/precision/nDCG、cross 覆盖，
含"单源无法满足跨源"的判定），纯离线可跑。

## 免责与数据

数据源自公开电商目录演示例（`catalog.jsonl` 产品提示文本 + 政策文本），
缓存文件由既有检索项目 `scripts/_precompute_embeddings.py` 生成。本仓库只读其数据产物。