import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [runDirectory, outputPath, previewDirectory, priorRunDirectory] = process.argv.slice(2);
if (!runDirectory || !outputPath || !previewDirectory) {
  throw new Error("Usage: node judge_excel.mjs RUN_DIRECTORY OUTPUT_XLSX PREVIEW_DIRECTORY [PRIOR_RUN_DIRECTORY]");
}

async function loadPilot(directory) {
  const [configText, auditText, raw] = await Promise.all([
    fs.readFile(path.join(directory, "judge_config.json"), "utf8"),
    fs.readFile(path.join(directory, "judge_integrity.json"), "utf8"),
    fs.readFile(path.join(directory, "judge_scores_raw.jsonl"), "utf8"),
  ]);
  const rows = raw.trim().split(/\r?\n/).map((line) => JSON.parse(line));
  if (!JSON.parse(auditText).valid || rows.length !== 20 || new Set(rows.map((r) => r.blind_id)).size !== 20) {
    throw new Error("A complete 20-record pilot is required");
  }
  return { config: JSON.parse(configText), rows };
}

const { config, rows: records } = await loadPilot(runDirectory);
const prior = priorRunDirectory ? await loadPilot(priorRunDirectory) : null;

const workbook = Workbook.create();
const comparison = prior ? workbook.worksheets.add("前后对照") : null;
const index = workbook.worksheets.add("评分索引");
const review = workbook.worksheets.add("逐条复核");
const mapping = workbook.worksheets.add("方法映射");
const navy = "#223A50";
const ink = "#182C3C";
const muted = "#4E6272";
const background = "#F0F5F8";
const note = "#FFF4D8";
const fontName = "Microsoft YaHei";
const dimensions = { correctness: ["正确性", 60], completeness: ["完整性", 20], logic: ["逻辑性", 20] };
const methods = { "llm-only": "LLM Only", "text-rag": "Text-RAG", "kg-rag": "KG-RAG", hybrid: "Hybrid KG-RAG" };
const materialLabels = { none: "无异常", insufficient_evidence: "证据不足", substantive_conflict: "实质冲突" };

function materialLabel(record) {
  const status = record.scores.reference_conflict;
  return materialLabels[status.category] ?? (status.exists ? "已标冲突" : "未标冲突");
}

function materialFlag(record) {
  const status = record.scores.reference_conflict;
  return status.category ? status.category !== "none" : status.exists;
}

function values(sheet, range, data) {
  sheet.getRange(range).values = data;
}
function font(sheet, range, options) {
  sheet.getRange(range).format.font = { name: fontName, size: 10, color: ink, ...options };
}
function width(sheet, col, pixels) {
  sheet.getRange(col + ":" + col).format.columnWidthPx = pixels;
}
function rowHeight(sheet, row, pixels, lastColumn) {
  sheet.getRange("A" + row + ":" + lastColumn + row).format.rowHeightPx = pixels;
}
function header(sheet, range) {
  const format = sheet.getRange(range).format;
  format.fill = navy;
  format.font = { name: fontName, size: 10, color: "#FFFFFF", bold: true };
  format.horizontalAlignment = "center";
  format.verticalAlignment = "center";
}
function title(sheet, text) {
  sheet.showGridLines = false;
  sheet.tabColor = navy;
  values(sheet, "A1", [[text]]);
  font(sheet, "A1", { size: 15, bold: true });
}
function literal(text) {
  return text.startsWith("=") ? "'" + text : text;
}
function visualLines(line) {
  let pixels = 0;
  for (const symbol of line) pixels += symbol.charCodeAt(0) < 128 ? 0.57 : 1;
  return Math.max(1, Math.ceil(pixels / 61));
}
function textBlocks(text) {
  const physicalLines = text.split(/\r?\n/).flatMap((line) => {
    const chars = [...line];
    return chars.length > 1000
      ? Array.from({ length: Math.ceil(chars.length / 1000) }, (_, i) => chars.slice(i * 1000, (i + 1) * 1000).join(""))
      : [line];
  });
  const blocks = [];
  let buffer = [];
  let count = 0;
  for (const line of physicalLines) {
    const height = visualLines(line);
    if (buffer.length && count + height > 20) {
      blocks.push(buffer.join("\n"));
      buffer = [];
      count = 0;
    }
    buffer.push(line);
    count += height;
  }
  blocks.push(buffer.join("\n"));
  return blocks;
}
function textHeight(text) {
  return Math.max(32, 18 * text.split("\n").reduce((count, line) => count + visualLines(line), 0) + 16);
}

title(index, "检修问答试评分");
for (const [col, px] of Object.entries({ A: 66, B: 148, C: 70, D: 106, E: 106, F: 106, G: 78, H: 96, I: 102 })) {
  width(index, col, px);
}
rowHeight(index, 1, 34, "I");
values(index, "A2", [[config.actual_models.join("、") + "    ·    5 题 × 4 条答案    ·    随机种子 " + config.seed]]);
font(index, "A2", { color: muted, italic: true });
rowHeight(index, 2, 25, "I");
values(index, "A4:I4", [["评分顺序", "盲评 ID", "题号", "正确性 / 60", "完整性 / 20", "逻辑性 / 20", "总分", "参考材料", "复核起始行"]]);
header(index, "A4:I4");
rowHeight(index, 4, 30, "I");
index.freezePanes.freezeRows(4);

title(review, "逐条复核");
width(review, "A", 140);
width(review, "B", 940);
rowHeight(review, 1, 34, "B");
values(review, "A2", [["复核说明"]]);
values(review, "B2", [["按随机顺序排列。黄色单元格留作人工记录。方法映射可在复核后查看。"]]);
values(review, "A3", [["评分材料"]]);
values(review, "B3", [["题干、参考原文和参考答案来自《检修评测结果.xlsx》C–E 列，待评价答案来自冻结的 DeepSeek 正式结果。"]]);
font(review, "A2:B3", { color: muted });
rowHeight(review, 2, 24, "B");
rowHeight(review, 3, 25, "B");

const indexRows = [];
let reviewRow = 5;
for (const record of records) {
  const r = reviewRow;
  const scores = record.scores;
  const fields = JSON.parse(record.messages[1].content);
  const scoreLine = record.blind_id + "    ·    " + Object.entries(dimensions)
    .map(([key, [label, limit]]) => label + " " + scores[key].score + "/" + limit).join("    ·    ")
    + "    ·    总分 " + record.total_score + "/100";
  values(review, "A" + r + ":B" + r, [[String(record.task_order).padStart(2, "0") + "  ·  题 " + record.question_id, scoreLine]]);
  header(review, "A" + r + ":B" + r);
  review.getRange("A" + r + ":B" + r).format.horizontalAlignment = "left";
  rowHeight(review, r, 30, "B");
  const deductions = Object.keys(dimensions).flatMap((key) => {
    const label = dimensions[key][0];
    return scores[key].deductions.length
      ? scores[key].deductions.map((d) => label + " −" + d.points + "  " + d.reason)
      : [label + "  无扣分"];
  }).join("\n");
  const baseRows = [
    ["题目", fields["问题"]],
    ["参考原文", fields["参考原文"]],
    ["参考答案", fields["参考答案"]],
    ["待评答案", fields["待评价答案"]],
    ["扣分理由", deductions],
    ["参考材料", [materialLabel(record), scores.reference_conflict.reason].filter(Boolean).join("\n")],
    ["人工复核", ""],
  ];
  if (scores.manual_review) {
    baseRows.splice(-1, 0, ["模型复核标记", scores.manual_review.required ? scores.manual_review.reason : "未标记"]);
  }
  const rows = baseRows.flatMap(([label, text]) =>
    textBlocks(text).map((block, offset) => [offset ? label + "（续）" : label, block]));
  const last = r + rows.length;
  values(review, "A" + (r + 1) + ":B" + last, rows.map(([label, text]) => [label, literal(text)]));
  font(review, "A" + (r + 1) + ":A" + last, { bold: true });
  font(review, "B" + (r + 1) + ":B" + last, {});
  review.getRange("A" + (r + 1) + ":A" + last).format.fill = background;
  review.getRange("A" + (r + 1) + ":B" + last).format.verticalAlignment = "top";
  review.getRange("B" + (r + 1) + ":B" + last).format.wrapText = true;
  rows.forEach(([label, text], offset) => {
    const row = r + offset + 1;
    if (label === "人工复核" || (label.startsWith("参考材料") && materialFlag(record)) ||
        (label.startsWith("模型复核标记") && scores.manual_review?.required)) {
      review.getRange("B" + row).format.fill = note;
    }
    rowHeight(review, row, textHeight(text), "B");
  });
  rowHeight(review, last + 1, 12, "B");
  reviewRow = last + 2;
  indexRows.push([
    record.task_order, record.blind_id, Number(record.question_id), scores.correctness.score,
    scores.completeness.score, scores.logic.score, record.total_score,
    materialLabel(record), r,
  ]);
}
const indexLast = 4 + indexRows.length;
values(index, "A5:I" + indexLast, indexRows);
font(index, "A5:I" + indexLast, {});
index.getRange("A5:I" + indexLast).format.verticalAlignment = "center";
index.getRange("A5:I" + indexLast).format.rowHeightPx = 24;
for (const column of ["A", "C", "H", "I"]) {
  index.getRange(column + "5:" + column + indexLast).format.horizontalAlignment = "center";
}
index.getRange("G5:G" + indexLast).format.font = { name: fontName, size: 10, color: ink, bold: true };
for (const [i, record] of records.entries()) {
  if (i % 2 === 1) index.getRange("A" + (i + 5) + ":I" + (i + 5)).format.fill = background;
  if (materialFlag(record)) index.getRange("H" + (i + 5)).format.fill = note;
}

title(mapping, "方法映射");
for (const [col, pixels] of Object.entries({ A: 80, B: 72, C: 154, D: 190, E: 255 })) width(mapping, col, pixels);
rowHeight(mapping, 1, 34, "E");
values(mapping, "A2", [["盲评结束后，按盲评 ID 将结果关联至实验方法。"]]);
font(mapping, "A2", { color: muted, italic: true });
rowHeight(mapping, 2, 26, "E");
values(mapping, "A4:E4", [["评分顺序", "题号", "盲评 ID", "实验方法", "答案 ID"]]);
header(mapping, "A4:E4");
rowHeight(mapping, 4, 28, "E");
const mapRows = records.map((record) => [
  record.task_order, Number(record.question_id), record.blind_id, methods[record.mode], record.answer_id,
]);
values(mapping, "A5:E" + indexLast, mapRows);
font(mapping, "A5:E" + indexLast, {});
mapping.getRange("A5:E" + indexLast).format.rowHeightPx = 24;
mapping.getRange("A5:B" + indexLast).format.horizontalAlignment = "center";
mapping.freezePanes.freezeRows(4);

if (comparison) {
  const priorById = new Map(prior.rows.map((record) => [record.blind_id, record]));
  const differences = records.map((record) => {
    const old = priorById.get(record.blind_id);
    if (!old || old.answer_id !== record.answer_id || old.question_id !== record.question_id ||
        old.mode !== record.mode || old.messages[1].content !== record.messages[1].content) {
      throw new Error("Pilot inputs differ for " + record.blind_id);
    }
    const deltas = Object.keys(dimensions).map((key) => record.scores[key].score - old.scores[key].score);
    return [record.blind_id, Number(record.question_id), ...deltas, old.total_score, record.total_score,
      record.total_score - old.total_score, materialLabel(old), materialLabel(record),
      record.scores.manual_review?.required ? "待复核" : "未标记"];
  });
  title(comparison, "检修问答试评分前后对照");
  for (const [col, px] of Object.entries({ A: 148, B: 68, C: 92, D: 92, E: 92, F: 80,
    G: 80, H: 78, I: 114, J: 116, K: 104 })) width(comparison, col, px);
  rowHeight(comparison, 1, 34, "K");
  values(comparison, "A2", [["分差 = 新版得分 − 初版得分。扣分及人工复核理由见‘逐条复核’。"]]);
  font(comparison, "A2", { color: muted });
  rowHeight(comparison, 2, 25, "K");
  values(comparison, "A4:K4", [["盲评 ID", "题号", "正确性差", "完整性差", "逻辑性差", "初版总分",
    "新版总分", "总分差", "初版参考标记", "新版参考状态", "人工复核"]]);
  header(comparison, "A4:K4");
  rowHeight(comparison, 4, 30, "K");
  values(comparison, "A5:K" + indexLast, differences);
  font(comparison, "A5:K" + indexLast, {});
  const cells = comparison.getRange("A5:K" + indexLast).format;
  cells.rowHeightPx = 24;
  cells.horizontalAlignment = "center";
  for (const [i, record] of records.entries()) {
    const row = i + 5;
    if (i % 2 === 1) comparison.getRange("A" + row + ":K" + row).format.fill = background;
    if (materialFlag(record)) comparison.getRange("J" + row).format.fill = note;
    if (record.scores.manual_review?.required) comparison.getRange("K" + row).format.fill = note;
  }
  comparison.freezePanes.freezeRows(4);
}

workbook.recalculate();
const result = await workbook.inspect({
  kind: "table", range: "评分索引!A4:I" + indexLast, include: "values,formulas",
  tableMaxRows: 6, tableMaxCols: 9, maxChars: 2400,
});
console.log(result.ndjson);
await fs.mkdir(path.dirname(outputPath), { recursive: true });
await fs.mkdir(previewDirectory, { recursive: true });
const previewRanges = [
  ["评分索引", "A1:I25", "score-index.png"],
  ["逐条复核", "A1:B12", "review-detail.png"],
  ["方法映射", "A1:E13", "method-key.png"],
];
if (comparison) previewRanges.push(["前后对照", "A1:K25", "comparison.png"]);
for (const [name, bounds, file] of previewRanges) {
  const preview = await workbook.render({ sheetName: name, range: bounds, format: "png", scale: 1 });
  await fs.writeFile(path.join(previewDirectory, file), new Uint8Array(await preview.arrayBuffer()));
}
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(outputPath);

