# 燃气轮机检修问答实验 v3.0

v3.0 从同一套 MAINT 数据生成 KG-RAG 和 Hybrid 答案，复用冻结的 LLM Only 和 Text-RAG 答案，再用 Judge v2.2 统一评分。

- [检索模块](../intelligent_KG_System_code_conference/conference_experiments/retrieval_v2.py)包含跨格式来源映射、单块 PR 文档回填和 Hybrid 短问三元组门控。
- [检索与生成入口](eval50_v30_run/run_retrieval.py)负责冻结输入校验、冒烟、断点续跑和结果合并。
- [评分入口](eval50_v30_run/run_judge.py)和 [Judge v2.2 提示词](eval50_v30_run/judge_prompt_v22.md)用于匿名评分与配对统计。

## 验证源码

在仓库根目录运行。

```bash
python -B -m unittest discover -s export_for_eval/eval50_v30_run -p test_v30.py -q
cd intelligent_KG_System_code_conference
python -B -m unittest discover -s conference_experiments/tests -q
```

## 实验依赖

- 在实验环境中提供 `export_for_eval/eval_set_50.jsonl` 和 `export_for_eval/eval50_v21_run/`、`export_for_eval/eval50_v22_ablation/` 的冻结产物。
- 将 v2.1 的 50 份生成输入记录置于 `export_for_eval/eval50_v30_run/inputs/v21_prepared/`，按题号命名。将冻结的 122 题实验产物放到 `intelligent_KG_System_code_conference/results/` 下原有运行目录。
- 在 MAINT 服务器以项目 Python 环境运行生成阶段。保留配置示例的本地凭据管理方式。在评分环境中设置 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。

## 运行顺序

从仓库根目录执行 `python -B export_for_eval/eval50_v30_run/run_retrieval.py setup`，生成冻结配置和仅含题干的清单。

在服务器的独立运行目录放置 `run_retrieval.py`、`v21_helpers.py`、`inputs/protocol.json` 和 `inputs/questions.json`。将实验包中的 `__init__.py`、`clients.py`、`export_v2.py`、`judge.py`、`retrieval.py`、`retrieval_v2.py`、`runner.py` 复制到该运行目录的 `frozen_code/conference_experiments/`。原样保留文件以通过 SHA-256 校验。

1. 在服务器端运行 `python -B run_retrieval.py generate`。将 `new_generations.jsonl`、`generation_config.json`、`snapshot.json` 和 `es_provenance_manifest.json` 同步到本地运行目录，再运行 `python -B export_for_eval/eval50_v30_run/run_retrieval.py smoke-check`。
2. 将通过后的 `smoke_check.json` 同步到服务端运行目录，执行 `python -B run_retrieval.py generate --full`。同步前述四个文件及 `prepared/` 回本地。
3. 在本地依次执行以下命令。

```bash
python -B export_for_eval/eval50_v30_run/run_retrieval.py merge
python -B export_for_eval/eval50_v30_run/run_judge.py score
python -B export_for_eval/eval50_v30_run/run_judge.py summary
```

Oreniva 适配器与 JSON 格式修复逻辑用于本次有记录的官方 `Arrearage` 续跑。对应检查点、响应和账户错误记录随私有实验产物保存。
