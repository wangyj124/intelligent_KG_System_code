# External 已解析 Markdown 批量建图

服务器目录：`/home/ai/sjtu26/er_external_batch`。
参考 er_maint_batch、er_ops_batch、er_pr_batch 的逐个上传、轮询和成功/失败记录流程。
Shell 为启动入口，Python 负责 JSON 状态解析与断点续跑。不调用 MinerU，不创建定时任务，不自动运行。

默认配置：

- 资料目录：`/home/wangyejun/对外版知识库/已解析`，递归读取 `.md`（含大小写后缀），忽略 `.meta`。
- 数据集名称：`External`。
- 构建接口：`http://127.0.0.1:30009/upload_pipeline/`。
- 进度接口：`http://127.0.0.1:30009/parse_status/`。
- 串行提交，一个文件成功或明确失败后才处理下一个。
- 每 5 秒查询一次。无进度 10 分钟告警、20 分钟暂停；心跳超过 2 分钟未更新或接口持续断连 2 分钟也暂停。不会因此自动重传。
- 86400 秒作为总时长保护；仍有持续进度时不会仅因达到这个时长而终止等待。

## 启动

SSH 登录后切换用户；入口会自动激活 sjtu26 conda 环境。

```bash
su - sjtu26
cd /home/ai/sjtu26/er_external_batch

# 仅扫描预览：不联网、不上传、不创建建图状态
bash batch_upload_md_external.sh --dry-run

# 前台正式执行全部 Markdown
bash batch_upload_md_external.sh
```

如果希望断开 SSH 后持续运行，使用以下命令，勿与前台命令同时执行：

```bash
cd /home/ai/sjtu26/er_external_batch
nohup bash batch_upload_md_external.sh >> batch_external.log 2>&1 &
echo $!
tail -f batch_external.log
```

也可先处理排序后的前一个文件或指定单个文件：

```bash
bash batch_upload_md_external.sh --limit 1
bash batch_upload_md_external.sh --md-file '/绝对路径/资料.md'
```

确认后再次不带 limit 执行，已成功文件会跳过。不要同时启动多个实例；同一脚本目录下有文件锁防止重复运行。
本脚本不启动或重启服务器服务。如构建接口未运行，可在 root 终端手动执行：

```bash
systemctl status kg-external-er.service --no-pager
systemctl start kg-external-er.service
```

## 日志与恢复

默认记录目录：`/home/ai/sjtu26/er_external_batch/External/build/`。

| 文件 | 内容 |
|---|---|
| state.json | 续跑主状态，包含原路径、上传名、内容指纹、task_id 和处理状态 |
| tasks.tsv | 状态、任务编号、上传名与原文件路径对照 |
| success.txt | 已成功文件 |
| failed.txt | 服务明确报告失败的文件 |
| read_failed.txt | 源文件读取失败 |
| all_md_files.txt | 本次处理顺序（未完成旧任务优先） |
| logs/*.status.json | 各文档最后一次进度响应与服务器日志 |
| alerts.log | 失败、中断、断连、无进度告警 |
| status.json | 当前文件、任务编号、阶段、已完成/总切片、心跳及进度时间 |

重跑相同启动命令：已成功文件跳过；已提交但未完成的文件只查询进度，不重复上传。
服务器每 30 秒记录任务心跳和抽取切片数。查询带 task_id，避免误查同名文档的其他任务。
服务启动时会将前一个进程遗留的 queued/processing/running 标记为 interrupted；该状态可以恢复，stalled 只表示疑似停滞，不能据此重复执行。

## 服务重启后的断点恢复（2026-09-11 更新）

```bash
cd /home/ai/sjtu26/er_external_batch
nohup bash batch_upload_md_external.sh --resume-interrupted >> batch_external.log 2>&1 &
tail -f batch_external.log
```

脚本优先检查未完成任务。只有接口确认 interrupted 且 resume_allowed=true，才会校验原资料内容指纹，调用 `/resume_pipeline/<旧task_id>`；服务端再次校验原上传文件，并拒绝同一文档的并发活动任务。
恢复不会重新上传文件，不会清理已有图谱；使用原文件名及中间结果，新建任务编号，跳过已完成的实体与关系切片。已有成功文件保持跳过。失败文件需另加 `--retry-failed` 才重试。
恢复请求响应丢失时脚本暂停，下次按文档名查询最新任务，不重复调用恢复接口。
本次部署没有自动执行上述命令；当前中断任务已保存全部1587个切片的实体结果，以及297个切片的关系结果。

```bash
# 查看告警与当前阶段
tail -f External/build/alerts.log
cat External/build/status.json
# 大型任务可调整无进度阈值（秒）
bash batch_upload_md_external.sh --resume-interrupted --warn-after 900 --stall-after 1800
```

告警写入终端、日志和 JSON 文件，不发送邮件或即时消息。准备重启构建服务时，先停止批量客户端提交，等当前任务完成；必须中途重启时，后续使用中断恢复机制。
上传网络超时可能意味着服务器已收到文件，因此暂停批次并保存 uncertain 状态。下次先查该固定文档名，绝不自动当作上传失败再次提交。
若一直查询不到任务，应人工核对服务器日志与上传记录；不要直接删除 state.json 强制重传。

对服务已明确返回 failed/error 的任务，默认跳过，排查原因后可执行：

```bash
bash batch_upload_md_external.sh --retry-failed
```

失败重试沿用相同上传名，服务器沿用已有流水线中间结果。若需要从头重建，应先核对 tasks.tsv 中的 document_name，按图谱说明清理该文档，再人工维护对应状态；脚本不会自动删除图谱或历史数据。

上传名按原文件绝对路径生成固定摘要，并保留可安全使用的原文件名部分，避免不同目录同名覆盖或随机命名重复入库。原资料不会被改名、写入或删除。
同一路径内容发生变化时停止批次，要求先确认已有知识处理方式。继续同一批次请保留资料路径、脚本目录和 dataset-name，不要丢失 state.json。
Ctrl+C 或结束客户端进程不会取消服务器已接收的任务；下次继续查询。

## 参数和离线测试

支持 `--md-dir`、`--md-file`、`--dataset-name`、`--base-dir`、`--limit`、`--status-interval`、`--max-wait`、`--retry-failed`、`--resume-interrupted`、`--warn-after`、`--stall-after`、`--connection-timeout`、`--dry-run`。端口固定为 external 的 30009。

```bash
bash batch_upload_md_external.sh --help
source /home/sjtu26/miniconda3/etc/profile.d/conda.sh
conda activate sjtu26
python -B -m unittest test_batch_upload_md_external -v
```

离线测试使用模拟接口，不向真实服务上传或写图谱。脚本沿用服务的 success 判据；正式构建后仍应结合任务日志与 Neo4j/ES 数据核对抽取质量。
