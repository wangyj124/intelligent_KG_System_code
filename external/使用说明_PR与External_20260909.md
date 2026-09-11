# 知识图谱系统使用说明（含 PR 与 External）

服务器：10.12.1.191（393-ai-01）。项目：`/home/sjtu26/intelligent_KG_System_code`。
本文件为新增说明，保留原 `/home/sjtu26/使用说明.md`。以下以当前源码和部署配置为准。

## 1. 环境

```bash
ssh root@10.12.1.191
su - sjtu26
source /home/sjtu26/miniconda3/etc/profile.d/conda.sh
conda activate sjtu26
cd /home/sjtu26/intelligent_KG_System_code
```

应用以 sjtu26 用户运行。本文 systemctl 管理命令在 root 终端执行。

## 2. 领域配置对照

| 领域 | 配置文件 | 构建 API | 问答 API | Neo4j Bolt | Neo4j 网页 | ES 知识索引 |
|---|---|---:|---:|---:|---:|---|
| maint 检修 | maint/maint_config.json | 30005 | 8002 | 7688 | 7475 | chunks_knowledge |
| ops 维保 | ops/ops_config.json | 30007 | 8003 | 7689 | 7476 | ops_chunks_knowledge |
| pr PR/FMEA | pr/pr_config.json | 30006 | 未配置专属路由 | 7690 | 7477 | chunks_knowledge_pr |
| external 对外文档 | external/external_config.json | 30009 | 8004 | 7695 | 7482 | external_chunks_knowledge |

表格表示配置，不代表所有旧领域服务已启动。停止容器的端口仍按预留处理：7691—7694、7478—7481 已被其他容器配置使用。
Elasticsearch 共用 `http://127.0.0.1:9201`，按索引隔离。

## 3. External 代码和资源

新目录为 `/home/sjtu26/intelligent_KG_System_code/external/`，基于服务器 ops 源码，保留完整构建流程。

- `generate_prompt_relation.py`：沿用 ops 格式，16 类实体、20 类关系，无额外编码映射或属性定义模块。
- `external_config.json`：只保存新领域差异配置；`config_loader.py` 从现有 `ops/ops_config.json` 读取基础模型、向量和数据库配置，再覆盖新领域配置。不要删除 ops 基础配置。
- `entities_json_to_csv.py`：与新 Schema 对齐的 16 类白名单。
- `extract_entities.py`、`extract_relations.py`：支持编号为 0 的首个切片，保留超过 7 字的实体。
- `neo4j_manage_entity.py`：按表头读取三列 CSV 中的 chunk_ids，确保图谱来源定位。
- `uploaded_docs/`、`out/`、`logs/`：分别保存本领域上传文档、中间结果、任务日志。
- `test_schema_compatibility.py`：覆盖长实体、切片 0、关系抽取、断点续跑、CSV 和入库来源字段。

实体类别为：系统、子系统、部件、零件、故障模式、故障原因、故障现象、参数、报警、检查方法、处理措施、检修任务、工具、材料、标准、文档。
实体输出为 `实体名称: 名称, 实体类别: 类别`，关系输出为 `<实体1, 关系类型, 具体动词, 实体2>`。
正常范围保留为本次确认的关系。参考 Schema 文档中的其他扩展属性不属于当前两阶段接口的自动抽取输出。

| 资源 | External 配置 |
|---|---|
| Neo4j 容器 | neo4j_external，镜像 neo4j:5.18-community |
| Neo4j 持久化 | /home/sjtu26/neo4j_external/data、/home/sjtu26/neo4j_external/logs |
| ES 向量索引 | external_chunks_knowledge，1024 维 |
| ES 任务索引 | external_pipeline_tasks |
| ES 聊天历史 | external_chat_history |

构建与问答均使用现有 bge-m3:latest 向量接口，调整时必须保持模型和维度一致。凭据从服务器现有配置读取，本文不记录密码或密钥。

## 4. 服务管理

新服务由 systemd 管理，设置开机启动和失败后重启。每次启动自动激活 sjtu26 conda 环境，SSH 断开不影响服务。

```bash
# root 终端
systemctl status kg-external-er.service kg-external-qa.service --no-pager
systemctl start kg-external-er.service kg-external-qa.service
# 修改对应代码或配置后
systemctl restart kg-external-er.service
systemctl restart kg-external-qa.service
journalctl -u kg-external-er.service -n 100 --no-pager
journalctl -u kg-external-qa.service -n 100 --no-pager
```

服务定义在 `/etc/systemd/system/kg-external-er.service` 和 `/etc/systemd/system/kg-external-qa.service`。
构建服务启动前确保 ES 和新 Neo4j 容器启动；Neo4j 设置 unless-stopped 重启策略。

```bash
# sjtu26 终端亦可操作 Docker
docker ps -a --filter name=neo4j_external --filter name=elasticsearch-kg
docker start elasticsearch-kg neo4j_external
curl -fsS http://127.0.0.1:30009/openapi.json
curl -fsS http://127.0.0.1:8004/health
```

ES 当前是单节点，yellow 时应检查主分片是否正常，不要为了消除 yellow 修改旧领域索引。
Neo4j 网页为 `http://10.12.1.191:7482`，Bolt 为 `bolt://10.12.1.191:7695`；使用现有 Neo4j 凭据。默认数据库名仍为 neo4j，external 是独立实例。

## 5. 上传资料构建图谱

建议将扫描件、PDF 和复杂 Word 先转换成 Markdown。原说明中的 MinerU 端口为 30008，其转换服务不属于本次部署，使用前需单独确认状态。

```bash
# 替换成自己的资料绝对路径
curl -X POST http://127.0.0.1:30009/upload_pipeline/ -F 'file=@/绝对路径/技术文档.md'
curl -G http://127.0.0.1:30009/parse_status/ --data-urlencode 'document_name=技术文档.md'
```

收到 task_id 仅表示任务已提交，需等待进度接口的 `data.chunk_status` 为 success。
任务日志为 `external/logs/<task_id>.log`。
流程：文档切块 → 实体抽取 → 白名单过滤及 CSV → 关系抽取 → Neo4j → 向量生成 → ES。
上传请使用普通文件名并避免不同资料同名；同名文件支持断点续跑，修订后的文档应先清理旧结果再上传。

Neo4j 节点带 `实体` 标签及类型标签，`locations` 保存文档和切片编号。可在 Browser 执行：

```cypher
MATCH (n:实体) RETURN n LIMIT 25;
MATCH (h:实体)-[r]->(t:实体) RETURN h,r,t LIMIT 25;
MATCH (n:实体) RETURN n.name,n.locations LIMIT 10;
```

## 6. 问答与来源

```bash
curl -N -X POST http://127.0.0.1:8004/ask -H 'Content-Type: application/json' -d '{"question":"燃料喷嘴包含哪些零件？","conversation_id":"external_demo_001"}'
curl http://127.0.0.1:8004/history/external_demo_001
```

检索沿用 ops：问题匹配实体 → 筛选实体 → 图谱关系和邻居 → locations 定位 ES 原文 → 语义重排 → 回答与引用。
因此必须同时完成图谱和 ES 入库，不能只向 Neo4j 手动写入节点就期待原文引用。
这一流程不同于 maint 的全文混合检索。沿用的 ops 路线在没有匹配实体时可能直接调用模型而没有引用；空库或未匹配时的回答不能作为已检索到资料的证据。

## 7. PR 领域补充

PR 使用 `pr/pr_config.json`，由根 `start_er.py` 支持。Neo4j 容器为 `neo4j_pr`。

```bash
# sjtu26 conda 环境，项目根目录下
docker start elasticsearch-kg neo4j_pr
KG_ER_DOMAIN=pr python start_er.py
```

另开终端操作：

```bash
curl -X POST http://127.0.0.1:30006/upload_pipeline/ -F 'file=@/绝对路径/PR报告.md'
curl -G http://127.0.0.1:30006/parse_status/ --data-urlencode 'document_name=PR报告.md'
```

PR 中间结果在项目 `out/pr/`；上传和日志仍在项目根目录的 `uploaded_docs/`、`logs/`。
PR 知识索引为 `chunks_knowledge_pr`，任务索引在 `pr/api_server.py` 固定为 `pipeline_tasks`，与 maint 共用。不要假定 PR 任务记录完全隔离，避免跨领域同名文件操作。
当前 QA 配置没有 pr 路由，不要直接用 `KG_QA_DOMAIN=pr` 启动。本次补充其现状说明，没有改造或启动 PR 服务。

## 8. 领域切换

原默认值保留：根 `config.json` 默认构建 pr，QA 配置默认问答 ops。
新增环境变量可覆盖默认值，便于不同进程选择各自领域：

```bash
KG_ER_DOMAIN=external python start_er.py
KG_QA_DOMAIN=external python start_qa.py
```

这些是前台手动运行方式，systemd 已占用端口时不要重复执行。日常优先使用 systemctl。
maint/ops 也可用对应环境变量启动；不设置时沿用原配置。

## 9. 清理、测试和备份

清理接口会删除图谱、ES 和中间结果，仅在确实要删除时使用完整、唯一的文件名主体，避免宽泛匹配。

```bash
curl -G -X DELETE http://127.0.0.1:30009/clean_document/ --data-urlencode 'keyword=需要删除的完整文件名主体'
curl -X DELETE http://127.0.0.1:8004/history/需要删除的会话ID
```

回归测试不调用模型、不写业务数据库：

```bash
cd /home/sjtu26/intelligent_KG_System_code/external
python -B -m unittest test_schema_compatibility -v
```

公共文件修改前备份在项目 `backups/external_deploy_20260909_092843/`。
回退先停止并禁用新应用服务，再按备份恢复公共文件。新数据库目录应保留，确认无所需数据后再单独处理。原使用说明无需恢复。

## 10. 本次部署验证

已用独立部署测试文档完成上传、实体和关系抽取、Neo4j 入库、1024 维向量入库、问答及聊天历史验证。
测试问题“燃料喷嘴包含哪些零件？”返回了喷嘴端盖，并包含原文片段、文档名和来源定位。
测试结束后已清除测试文档、会话以及测试产生的占位节点。新 Neo4j 节点和关系为空，三个 external ES 索引为空，可开始导入正式资料。
原默认构建 pr、默认问答 ops 保持不变，新服务通过环境变量选择 external。

## 11. 中断恢复与进度告警（2026-09-11）

External 构建服务重启时将前一进程遗留任务标记为 interrupted，不再长期保留 processing。
`/parse_status/` 支持可选 task_id，返回 stage、completed_chunks、total_chunks、heartbeat_epoch、progress_epoch、error 和 resume_allowed。
运行任务每30秒更新心跳和切片进度。仅心跳正常不代表处理进度正常。

批量脚本在 `/home/ai/sjtu26/er_external_batch/`，读取 `/home/wangyejun/对外版知识库/已解析` 的 Markdown，不调用 MinerU。
默认无进度10分钟告警、20分钟暂停；心跳超过2分钟未更新或接口持续断连2分钟也暂停。告警保存在 `External/build/alerts.log`，当前阶段在 `External/build/status.json`。

在 sjtu26 用户下由使用者手动执行：

```bash
cd /home/ai/sjtu26/er_external_batch
nohup bash batch_upload_md_external.sh --resume-interrupted >> batch_external.log 2>&1 &
tail -f batch_external.log
```

此选项只恢复服务确认的 interrupted 任务：校验源文件与原上传文件内容，调用恢复接口生成新任务编号，复用原中间结果。已成功文档跳过，疑似停滞不会自动重传。
旧任务 `task_e9dc1d43` 已保存实体抽取1587/1587、关系抽取297/1587；本次修改后未自动开始恢复，由使用者执行上面的命令。
修改前备份在项目 `backups/task_recovery_20260911_081345/`。
