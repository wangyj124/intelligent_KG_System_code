# 燃气轮机检修问答实验

在服务器副本目录启动。在原项目配置路径下进程内读取 MAINT、QA 配置。数据连接固定为 MAINT 的 Neo4j 数据库和 ES 知识索引。全部模式使用单轮问题，不接入线上问答服务的会话、历史库和角标后处理。

## 运行

~~~bash
source /home/sjtu26/miniconda3/etc/profile.d/conda.sh
conda activate sjtu26
cd /home/sjtu26/intelligent_KG_System_code_conference

python -m unittest discover -s conference_experiments/tests -v

python -m conference_experiments \
  --question '检修计划同时记录等效运行小时数与启机次数时，分别应怎样解读这两个量？' \
  --mode all --output results/one-question.jsonl

python -m conference_experiments \
  --questions conference_experiments/smoke_questions.json --mode all \
  --settings conference_experiments/smoke_settings.json \
  --output results/smoke-repeat.jsonl

python -m conference_experiments.tests.check_smoke \
  results/smoke-repeat.jsonl conference_experiments/smoke_questions.json
~~~

单独选择模式时，可传入 llm-only、text-rag、kg-rag 或 hybrid。使用 all 时，同题四组共享一个批次标识以及同一批次查询视图。--questions 接受由 id、question 对象组成的 JSON 数组。每次运行使用新的 JSONL 文件名。

## 方法和参数

Text-RAG 的 BM25 和 kNN 独立召回，每路 50 条。实验代码采用 RRF 融合，避免 ES 原生 RRF 的许可证依赖。KG-RAG 匹配实体名，按需用 LLM 筛选实体，遍历一跳邻居，再用来源文件和字符串块号定位 ES 原文。关联块按实体出现次数初排，前 50 条以余弦相似度重排。默认两个基线各保留 Top-20。Hybrid 直接运行同样的两个基线检索器，对两组 Top-20 结果再次做 RRF。块身份优先用 global_id，其次是 ES _id，再回退至来源文件和块号。两级 RRF 默认常数为 60。

两种图谱模式用同样的三元组构造规则。优先读取 fullType，回退到 type 和 subType。关系查询优先排列头尾均入选的边，随后按名称、语义和 ID 稳定排序。保持边的方向，按头、关系语义、尾去重。保留原始边和其位置供审计。单字符实体从候选中排除，含 ASCII 字母、数字或下划线的实体首尾按 ASCII 词边界匹配，允许英文缩写贴着中文出现。默认最多提交 20 条三元组，含标题字符的三元组子预算为 5,000。三种 RAG 共用最终 Top-10 和 100,000 字符证据上限，子预算计入总预算。三元组完整加入，最后一个放不下的文本块可截取并加标记。原文是主要依据，关系是辅助证据。LLM Only 提交空证据区，基础 Prompt 允许模型在缺少原文时依据自身知识回答。

--settings 接受 retrieval 和 generation 两组可选覆盖项。完整的检索配置见 retrieval.py 中的 Settings。生成模型名取服务器 QA 配置，实验默认 temperature=0、max_tokens=4096，可覆盖 model、temperature、max_tokens。smoke_settings.json 使用相同的生成参数。字符预算统计证据区，实际消息的总字符数另外保存在 input.messages_chars。

~~~json
{
  "retrieval": {
    "bm25_top_k": 50,
    "knn_top_k": 50,
    "knn_num_candidates": 100,
    "graph_rerank_top_k": 50,
    "branch_top_k": 20,
    "final_top_k": 10,
    "rrf_constant": 60,
    "triple_top_k": 20,
    "triple_max_chars": 5000,
    "context_max_chars": 100000
  },
  "generation": {
    "temperature": 0,
    "max_tokens": 4096
  }
}
~~~

## 审计和快照

- JSONL 每行记录一个问题和模式。retrieval.chunks 是原文和块标识目录，各阶段排名通过 key 引用。graph 段记录匹配实体、筛选结果、邻居、关系、请求位置、未命中位置和语义分数。context 和 messages 保存实际提交的证据与消息。input 保存入模字符数和块、三元组数量。generation_finish_reason、generation_truncated 和 generation_usage 记录网关返回的数据。
- retrieval_status 为 empty 时表示正常空召回，location_partial 和 location_failure 表示部分或全部图谱原文定位失败。服务异常记录 stage 与 code。检索异常时保留已获得的检索记录，生成异常时保留已提交的消息。Hybrid 的一条路径正常为空时仍使用另一条路径。
- 同批次各文本查询共享一个 ES PIT。Neo4j 使用只读会话，以批次起止的数据库 ID 和事务日志文件指纹校验图谱在窗口内稳定。旁车 snapshot.json 保存参数和检查结果，批次快照无法验证时 valid 为 false。该校验适用于同一台服务器上的 MAINT 数据库，不提供跨批次历史快照恢复或横跨 Neo4j 和 ES 的分布式事务。
- LLM Only 单独运行时只初始化生成客户端。all 模式下每题只计算一次文本检索和一次图谱检索，Hybrid 直接复用两条分支。实际墙钟写入 elapsed_s.retrieval_wall 和 actual_total。横向比较使用 elapsed_s.retrieval 和 total，按各方法使用的分支归因。向量开销对使用它的单路分别计入，Hybrid 只计一次，再加融合耗时。三个方法各自生成答案。

## 正式题原文与文档覆盖

~~~bash
python -m conference_experiments.coverage \
  --references results/coverage-input-20261127.json \
  --output-dir results/coverage-repeat
~~~

输入包含 workbook 元数据和 rows。每行记录工作簿 row、id、chapter、question、reference_text。检查在同一个 ES PIT 扫描原文块，用工作簿章节号建立 AE94.3A 大修手册章节文件候选，并核对 Neo4j 实体和边的 source_files。参考原文依次检查单块逐字、规范化、连续块规范化匹配。近似匹配仅提供人工复核候选。报告包含逐行 CSV、JSONL、统计及快照摘要。

