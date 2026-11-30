import fs from "node:fs/promises";
import { createReadStream } from "node:fs";
import path from "node:path";
import { createInterface } from "node:readline";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [runDir, sourceAnswers, previewDir] = process.argv.slice(2);
if (!runDir || !sourceAnswers || !previewDir) {
  throw new Error("Usage: node judge_report_excel.mjs RUN_DIRECTORY SOURCE_ANSWERS_JSONL PREVIEW_DIRECTORY");
}

async function readJson(name) {
  return JSON.parse(await fs.readFile(path.join(runDir, name), "utf8"));
}

const [audit, summary, config, raw] = await Promise.all([
  readJson("integrity.json"), readJson("evaluation_summary.json"), readJson("judge_config.json"),
  fs.readFile(path.join(runDir, "judge_scores_raw.jsonl"), "utf8"),
]);
const records = raw.trim().split(/\r?\n/).map(JSON.parse);
if (!audit.valid || records.length !== 488 || summary.record_count !== records.length) {
  throw new Error("The verified 488-record formal run is required");
}

const modeLabels = { "llm-only": "LLM Only", "text-rag": "Text-RAG", "kg-rag": "KG-RAG", hybrid: "Hybrid KG-RAG" };
const modes = Object.keys(modeLabels);
const dimensions = { correctness: "正确性 / 60", completeness: "完整性 / 20", logic: "逻辑性 / 20", total: "总分 / 100" };
const categories = { none: "无异常", insufficient_evidence: "证据不足", substantive_conflict: "实质冲突" };
const reviewSources = { judge_flag: "模型标记", reference_category_inconsistent: "同题材料状态不一致", substantive_conflict: "实质冲突" };
const navy = "#223A50";
const tint = "#F0F5F8";
const amber = "#FFF2D5";
const fontName = "Microsoft YaHei";

const answers = new Map();
for await (const line of createInterface({ input: createReadStream(sourceAnswers, { encoding: "utf8" }), crlfDelay: Infinity })) {
  const row = JSON.parse(line);
  if (answers.has(row.answer_id)) throw new Error("Duplicate source answer ID");
  answers.set(row.answer_id, row.answer);
}
if (answers.size !== records.length) throw new Error("Source answers are incomplete");
const rowById = new Map(records.map((row) => [row.blind_id, row]));
records.sort((a, b) => Number(a.question_id) - Number(b.question_id) || modes.indexOf(a.mode) - modes.indexOf(b.mode));

function col(index) {
  return String.fromCharCode(65 + index);
}

function setRows(sheet, start, rows) {
  if (!rows.length) return;
  for (const row of rows) {
    for (const value of row) {
      if (typeof value === "string" && value.length > 32767) throw new Error("Excel cell text exceeds 32,767 characters");
    }
  }
  sheet.getRange(`A${start}:${col(rows[0].length - 1)}${start + rows.length - 1}`).values = rows;
}

function newSheet(workbook, name, title, note, widths) {
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;
  sheet.tabColor = navy;
  widths.forEach((width, i) => { sheet.getRange(`${col(i)}:${col(i)}`).format.columnWidthPx = width; });
  setRows(sheet, 1, [[title]]);
  sheet.getRange("A1").format.font = { name: fontName, size: 15, color: navy, bold: true };
  sheet.getRange("A1").format.rowHeightPx = 35;
  setRows(sheet, 2, [[note]]);
  sheet.getRange("A2").format.font = { name: fontName, size: 10, color: "#53697D" };
  sheet.getRange("A2").format.rowHeightPx = 25;
  return sheet;
}

function writeTable(sheet, headerRow, headers, rows, rowHeight = 25) {
  const lastCol = col(headers.length - 1);
  setRows(sheet, headerRow, [headers]);
  const head = sheet.getRange(`A${headerRow}:${lastCol}${headerRow}`).format;
  head.fill = navy;
  head.font = { name: fontName, size: 10, color: "#FFFFFF", bold: true };
  head.verticalAlignment = "center";
  head.rowHeightPx = 31;
  setRows(sheet, headerRow + 1, rows);
  if (!rows.length) return;
  const body = sheet.getRange(`A${headerRow + 1}:${lastCol}${headerRow + rows.length}`).format;
  body.font = { name: fontName, size: 10, color: "#182C3C" };
  body.rowHeightPx = rowHeight;
  body.verticalAlignment = rowHeight > 40 ? "top" : "center";
  body.wrapText = rowHeight > 40;
}

function filterTable(sheet, headers, rowCount, name) {
  if (!rowCount) return;
  const table = sheet.tables.add(`A4:${col(headers.length - 1)}${4 + rowCount}`, true, name);
  table.style = "TableStyleMedium2";
  table.showFilterButton = true;
  sheet.freezePanes.freezeRows(4);
}

function originalAnswer(record) {
  const answer = answers.get(record.answer_id);
  if (typeof answer !== "string") throw new Error(`Missing source answer for ${record.blind_id}`);
  return answer.startsWith("=") ? "'" + answer : answer;
}

function deductions(record, key) {
  const items = record.scores[key].deductions;
  return items.length ? items.map((item) => `−${item.points}  ${item.reason}`).join("\n") : "无扣分";
}

const evaluation = Workbook.create();
const overview = newSheet(evaluation, "总体统计", "检修问答正式评分", `${config.prompt_version}  ·  ${config.actual_models.join("、")}  ·  ${summary.question_count} 题 × 4 种方法`,
  [152, 140, 106, 107, 106, 100, 91, 94, 91]);
const descriptive = modes.flatMap((mode) => Object.entries(dimensions).map(([key, label]) => {
  const stats = summary.descriptive_statistics[mode][key];
  return [modeLabels[mode], label, stats.n, stats.mean, stats.sample_std, stats.median];
}));
writeTable(overview, 4, ["方法", "评分维度", "样本数", "均值", "样本标准差", "中位数"], descriptive);
overview.getRange("D5:F20").format.numberFormat = "0.00";
for (const r of [8, 12, 16, 20]) overview.getRange(`A${r}:F${r}`).format.fill = tint;
setRows(overview, 22, [["Hybrid 配对比较"]]);
setRows(overview, 23, [["按题配对，差值为 Hybrid 减基线。95% 百分位区间基于 10,000 次题目重采样。"]]);
writeTable(overview, 24, ["基线方法", "配对题数", "平均差值", "95% CI 下限", "95% CI 上限", "胜", "平", "负"],
  summary.hybrid_paired_differences.map((p) => [modeLabels[p.baseline], p.n, p.mean_difference, ...p.bootstrap_95_percent_ci, p.wins, p.ties, p.losses]));
overview.getRange("C25:E27").format.numberFormat = "0.00";
writeTable(overview, 30, ["方法", "独占第一", "并列第一", "未列第一"], modes.map((mode) => {
  const counts = summary.first_place_counts[mode];
  return [modeLabels[mode], counts.sole_first, counts.tied_first, counts.below_first];
}));
writeTable(overview, 37, ["左侧方法", "右侧方法", "左胜", "平", "左负"], summary.pairwise_question_outcomes.map((p) => [
  modeLabels[p.left], modeLabels[p.right], p.wins, p.ties, p.losses,
]));

const questions = newSheet(evaluation, "逐题总分", "逐题总分与胜负", "同题总分最高的全部方法均列于最后一列。", [65, 122, 122, 122, 135, 320]);
const questionHeaders = ["题号", ...modes.map((m) => modeLabels[m]), "最高分方法"];
writeTable(questions, 4, questionHeaders, summary.per_question.map((q) => [
  Number(q.question_id), ...modes.map((mode) => q.total_scores[mode]), q.highest_scoring_methods.map((mode) => modeLabels[mode]).join("、"),
]));
filterTable(questions, questionHeaders, summary.per_question.length, "QuestionTotals");

const details = newSheet(evaluation, "答案与扣分", "答案与逐项扣分", "按题号查看四种方法。长文本可选中单元格，在编辑栏中展开全文。",
  [63, 135, 68, 68, 68, 68, 270, 530, 350, 350, 350, 100, 145]);
const detailHeaders = ["题号", "方法", "正确性", "完整性", "逻辑性", "总分", "问题", "原始答案", "正确性扣分", "完整性扣分", "逻辑性扣分", "参考状态", "盲评 ID"];
writeTable(details, 4, detailHeaders, records.map((record) => [
  Number(record.question_id), modeLabels[record.mode], ...Object.keys(dimensions).slice(0, 3).map((key) => record.scores[key].score),
  record.total_score, JSON.parse(record.messages[1].content)["问题"], originalAnswer(record),
  deductions(record, "correctness"), deductions(record, "completeness"), deductions(record, "logic"),
  categories[record.scores.reference_conflict.category], record.blind_id,
]), 105);
filterTable(details, detailHeaders, records.length, "ScoredAnswers");

const reviewBook = Workbook.create();
const review = newSheet(reviewBook, "待复核记录", "检修问答人工复核", "复核队列包含模型标记、同题材料状态不一致及实质冲突。浅黄色列供填写人工结论。",
  [63, 145, 75, 190, 100, 300, 300, 280, 320, 320, 485, 420, 145, 210]);
const reviewHeaders = ["题号", "方法", "总分", "入队原因", "参考状态", "模型复核理由", "参考状态理由", "问题", "参考原文", "参考答案", "原始答案", "逐项扣分", "盲评 ID", "人工复核结论"];
const queue = summary.reference_and_review.manual_review_queue;
writeTable(review, 4, reviewHeaders, queue.map((item) => {
  const record = rowById.get(item.blind_id);
  const fields = JSON.parse(record.messages[1].content);
  const reviewReason = item.manual_review.reason || "";
  const points = Object.keys(dimensions).slice(0, 3).map((key) => `${dimensions[key]}\n${deductions(record, key)}`).join("\n");
  return [Number(item.question_id), modeLabels[item.mode], record.total_score, item.sources.map((s) => reviewSources[s]).join("\n"),
    categories[item.reference_material.category], reviewReason, item.reference_material.reason, fields["问题"],
    fields["参考原文"], fields["参考答案"], originalAnswer(record), points, record.blind_id, null];
}), 120);
filterTable(review, reviewHeaders, queue.length, "ManualReview");
if (queue.length) review.getRange(`N5:N${4 + queue.length}`).format.fill = amber;

await fs.mkdir(previewDir, { recursive: true });
for (const [book, sheetName, range, filename] of [
  [evaluation, "总体统计", "A1:H34", "overview.png"],
  [evaluation, "逐题总分", "A1:F12", "question-scores.png"],
  [evaluation, "答案与扣分", "A1:H7", "score-details.png"],
  [reviewBook, "待复核记录", "A1:G7", "manual-review.png"],
]) {
  const preview = await book.render({ sheetName, range, format: "png", scale: 1 });
  await fs.writeFile(path.join(previewDir, filename), new Uint8Array(await preview.arrayBuffer()));
}

for (const [book, name] of [[evaluation, "evaluation_results.xlsx"], [reviewBook, "manual_review.xlsx"]]) {
  const workbookFile = await SpreadsheetFile.exportXlsx(book);
  await workbookFile.save(path.join(runDir, name));
}
