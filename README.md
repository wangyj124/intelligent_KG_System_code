# intelligent_KG_System_code

知识图谱构建与问答系统源码，包含 ops、maint、qa 及 external 工具。

## 本地配置

首次克隆后，将以下示例复制为对应配置文件，并在本机填写服务地址及凭据：

- `config.example.json` → `config.json`
- `ops/ops_config.example.json` → `ops/ops_config.json`
- `qa/qa_config.example.json` → `qa/qa_config.json`
- `maint/maint_config.example.json` → `maint/maint_config.json`

示例配置中的凭据已清空。真实配置、上传文档、运行输出、日志和缓存不纳入版本控制。

入口文件为 `start_er.py` 与 `start_qa.py`。运行前需配置所用模型、数据库和 Python 依赖；本次上传不代表服务已部署或通过端到端运行验证。

External 批量处理工具参见 `external/README_external_batch.md`。

## 会议实验

当前 v3.0 检索、生成和盲审源码见 [实验目录](export_for_eval/README.md)。四种问答模式和通用实验工具见 [conference_experiments](intelligent_KG_System_code_conference/conference_experiments/README.md)。
