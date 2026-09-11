"""
system_nodes_add.py —— 系统功能维度标注模块

职责：
    读取过滤后的实体 CSV，对每个实体的类型进行「人机料法环」五维度归并标注，
    在 CSV 中新增"系统属性"列并写入输出文件，供 Neo4j 导入时建立 System 节点关联。

输入（run_system_category_labeling）：
    input_csv_path  (str) : entities_json_to_csv 生成的实体 CSV 文件路径
                            格式：CSV，表头为 实体名称, 实体类型, chunk_ids
    output_csv_path (str) : 标注后的输出 CSV 文件路径

输出（run_system_category_labeling）：
    UTF-8 CSV 文件，表头为：实体名称, 实体类型, 系统属性, chunk_ids
    "系统属性"列的取值为 system_category_definition 中定义的 11 个维度之一，
    或 "其他"（规则和 LLM 均无法归类时）

标注策略（三层优先级）：
    1. 规则层（RULE_MAP）：完全匹配实体类型字符串，直接返回目标维度，不调用 LLM
    2. 关键词规则兜底：对类型字符串做关键词包含判断，处理轻微变体
    3. LLM 兜底：规则无法覆盖的边缘情况，调用 call_llm 进行分类

二次开发提示：
    - 新增维度：在 system_category_definition 和 RULE_MAP 中同步添加
    - 修改 LLM 分类 Prompt：修改 generate_classification_prompt 函数
    - 当前 LLM 分类调用为同步串行，无并发保护
"""

import csv
import argparse
from llm_caller_relation import call_llm

# ══════════════════════════════════════════════════════════════════
# 系统功能维度定义（对应甲方「人机料法环」五大维度）
# 作用：
#   1. 作为 LLM 分类 Prompt 的定义文本（generate_classification_prompt 使用）
#   2. 作为 TARGET_KEYS 的来源，用于从 LLM 输出中提取合法类别名
#
# 二次开发：修改此字典以调整 LLM 分类时的维度定义和示例
# ══════════════════════════════════════════════════════════════════
system_category_definition = {

    # ── 【人】维度 ────────────────────────────────────────────────
    "检修人员":
        "参与燃烧室检修全流程的人员角色或工种"
        "（如 检修工程师、焊接工、无损检测员、质检员、班组长）。",

    # ── 【机】维度 —— 三层设备层级 ──────────────────────────────
    "系统":
        "燃气轮机的顶层功能系统，作为独立运行单元"
        "（如 燃烧室、透平、进气系统、排气系统、压气机）。",

    "子系统":
        "系统内部按功能划分的二级模块"
        "（如 燃料供给子系统、点火子系统、燃烧维持子系统、监测子系统）。",

    "部件":
        "子系统的具体物理组成单元，可独立拆装或检修"
        "（如 燃料喷嘴、火焰筒、旋流器、火焰稳定器、点火器、"
        "热电偶、压力传感器、火焰探测器、燃料总管、分支管、连接件）。",

    # ── 【料】维度 ────────────────────────────────────────────────
    "操作工具":
        "检修过程中使用的工具、量具、夹具、专用设备"
        "（如 力矩扳手、内窥镜、吊装夹具、框式水平仪、游标卡尺、"
        "研磨工具、清洗设备、DG编号专用工装）。",

    # ── 【法】维度 —— 故障分析链 + 检修方法 ────────────────────
    "故障模式":
        "部件发生的具体失效或异常形式"
        "（如 裂纹、烧蚀、积碳、变形、泄漏、堵塞、磨损、断裂、腐蚀、松动）。",

    "故障原因":
        "导致故障模式发生的根本原因或机理"
        "（如 热疲劳、高温氧化、燃烧不稳定、冷却不足、装配偏差、"
        "燃料污染、振动超限、材料老化）。",

    "故障症状":
        "故障模式的外在可观测表现，用于诊断判据"
        "（如 排气温度异常、振动值超标、火焰熄灭、燃油压差增大、"
        "外观色变、异响、渗漏痕迹）。",

    "检修措施":
        "针对故障模式采取的具体处理或修复动作"
        "（如 更换喷嘴、补焊裂纹、打磨修复、清洗积碳、"
        "研磨密封面、重新校中、整体更换火焰筒）。",

    "检查方法":
        "用于发现或确认故障的检测手段或技术"
        "（如 目视检查、荧光渗透检测、超声波检测、内窥镜检查、"
        "尺寸测量、压力试验、磁粉检测、硬度测试）。",

    # ── 【环】维度 ────────────────────────────────────────────────
    "运行数据":
        "反映燃机运行历史和当前状态的量化参数"
        "（如 等效运行小时数、启动次数、快速升负荷次数、"
        "大修间隔小时数、小修间隔小时数、排气温度、振动幅值）。",
}

# 所有合法的目标维度名称，用于从 LLM 输出中提取匹配结果
TARGET_KEYS = list(system_category_definition.keys())

# ── 规则层：原始实体类型 → 系统功能维度的确定性映射 ─────────────────
# 对于 extract_entities 产出的标准类型名，直接映射无需调用 LLM，
# 提高速度和输出稳定性。
# 二次开发：若实体类型名称有变动，同步更新此字典。
RULE_MAP = {
    "系统":     "系统",
    "子系统":   "子系统",
    "部件":     "部件",
    "检修人员": "检修人员",
    "操作工具": "操作工具",
    "故障模式": "故障模式",
    "故障原因": "故障原因",
    "故障症状": "故障症状",
    "检修措施": "检修措施",
    "检查方法": "检查方法",
    "运行数据": "运行数据",
}


def generate_classification_prompt(entity_name: str, old_category: str):
    """
    生成用于 LLM 兜底分类的 Prompt（仅在规则层无法覆盖时调用）。

    参数：
        entity_name   (str) : 待分类的实体名称
        old_category  (str) : 实体当前的类型标注（来自实体识别阶段）

    返回：
        (context, prompt) : (str, str)
            context : 系统侧 Prompt，包含所有维度定义和判断逻辑
            prompt  : 用户侧 Prompt，包含待分类的实体信息
    """
    system_defs = '\n'.join([f"- {k}: {v}" for k, v in system_category_definition.items()])

    context = f"""你是一位燃气轮机燃烧室检修领域的资深专家。
你的任务是将给定的实体映射到燃烧室检修知识图谱的【系统功能维度分类】中。

<分类定义>
{system_defs}

<判断逻辑>
1. 实体是燃烧室、透平、进排气等顶层单元 → 归类为 [系统]
2. 实体是燃料供给、点火、燃烧维持、监测等功能模块 → 归类为 [子系统]
3. 实体是可独立拆装的物理单元（喷嘴、筒体、传感器等） → 归类为 [部件]
4. 实体是裂纹、烧蚀、堵塞、变形等失效形式 → 归类为 [故障模式]
5. 实体是热疲劳、高温氧化、振动超限等机理描述 → 归类为 [故障原因]
6. 实体是排温异常、压差增大等可观测现象 → 归类为 [故障症状]
7. 实体是更换、补焊、打磨、清洗等具体处理动作（名词化） → 归类为 [检修措施]
8. 实体是目视检查、渗透检测、超声波检测等检测手段 → 归类为 [检查方法]
9. 实体是扳手、内窥镜、夹具、量具等工具 → 归类为 [操作工具]
10. 实体是等效运行小时、启动次数等量化运行参数 → 归类为 [运行数据]
11. 实体是检修工程师、质检员等人员角色 → 归类为 [检修人员]
严格基于实体名称和原分类进行推断，不得臆造。"""

    prompt = f"""请对以下实体进行分类：

实体名称：{entity_name}
原分类：{old_category}

请从上述定义的类别中选择最匹配的一个。
只输出分类名称，不要输出任何解释或其他文字。"""

    return context, prompt


def query_classification(entity_name: str, old_category: str) -> str:
    """
    对单个实体进行系统功能维度归类，三层优先级策略：
        1. RULE_MAP 精确匹配 → 直接返回，不调用 LLM
        2. 关键词规则兜底 → 处理类型名轻微变体，不调用 LLM
        3. LLM 兜底 → 规则均无法覆盖时调用 LLM

    参数：
        entity_name  (str) : 实体名称
        old_category (str) : 实体当前类型（来自实体识别阶段）

    返回：
        str : 归类后的系统功能维度名称（TARGET_KEYS 之一），或 "其他"
    """
    stripped = old_category.strip()

    # 第 1 层：精确规则匹配
    if stripped in RULE_MAP:
        return RULE_MAP[stripped]

    # 第 2 层：关键词模糊匹配（处理实体类型名有轻微变体的情况）
    if any(kw in stripped for kw in ("人员", "检修员", "工程师")):
        return "检修人员"
    if any(kw in stripped for kw in ("工具", "量具", "夹具", "吊具")):
        return "操作工具"
    if any(kw in stripped for kw in ("故障模式", "失效模式", "失效形式")):
        return "故障模式"
    if any(kw in stripped for kw in ("故障原因", "失效原因", "机理")):
        return "故障原因"
    if any(kw in stripped for kw in ("故障症状", "异常现象", "症状")):
        return "故障症状"
    if any(kw in stripped for kw in ("检修措施", "处理措施", "修复")):
        return "检修措施"
    if any(kw in stripped for kw in ("检查方法", "检测方法", "检测手段")):
        return "检查方法"
    if any(kw in stripped for kw in ("运行数据", "运行参数", "运行小时")):
        return "运行数据"

    # 第 3 层：LLM 兜底（规则无法覆盖的边缘情况）
    context, prompt = generate_classification_prompt(entity_name, old_category)
    result_text = call_llm(prompt, context, mode="classification")

    # 从 LLM 输出中提取合法的维度名称
    result = result_text.strip().replace("'", "").replace('"', "")
    for key in TARGET_KEYS:
        if key in result:
            return key

    # 三层均无法归类，返回 "其他"
    return "其他"


def run_system_category_labeling(input_csv_path: str, output_csv_path: str):
    """
    对实体 CSV 逐行进行系统功能维度标注，在原有列基础上新增"系统属性"列。

    输入：
        input_csv_path  (str) : entities_json_to_csv 输出的 CSV 文件路径
                                表头：实体名称, 实体类型, chunk_ids

    输出：
        output_csv_path (str) : 标注后的 CSV 文件路径
                                表头：实体名称, 实体类型, 系统属性, chunk_ids
                                "系统属性"插入在第 3 列（实体类型之后）

    容错机制：
        单行处理异常时写入 "Error" 并继续，不中断整体流程。
    """
    print(f"开始处理: {input_csv_path} -> {output_csv_path}")

    with open(input_csv_path, 'r', encoding='utf-8') as f_in, \
            open(output_csv_path, 'w', encoding='utf-8', newline='') as f_out:

        reader = csv.reader(f_in)
        writer = csv.writer(f_out)

        try:
            header = next(reader)
        except StopIteration:
            print("CSV 文件为空")
            return

        # 检测是否有标准表头，有则写入新表头（在第 2 列后插入"系统属性"）
        if "实体名称" in header[0] or "Name" in header[0]:
            new_header = [header[0], header[1], "系统属性"] + header[2:]
            writer.writerow(new_header)

        # 若首行不是表头（无"实体名称"），则将其加入待处理行
        rows_to_process = []
        if not ("实体名称" in header[0]):
            rows_to_process.append(header)
        for row in reader:
            rows_to_process.append(row)

        total = len(rows_to_process)
        count = 0

        for row in rows_to_process:
            if not row:
                continue

            entity_name = row[0]
            entity_type = row[1]
            chunk_ids = row[2:]  # 第 3 列及之后为 chunk_ids

            try:
                # 对当前实体进行维度归类
                category = query_classification(entity_name, entity_type)
                # 写入：实体名称 | 实体类型 | 系统属性 | chunk_ids...
                writer.writerow([entity_name, entity_type, category] + chunk_ids)
                count += 1
                if count % 10 == 0:
                    print(f"进度: {count}/{total} - {entity_name} -> {category}")
            except Exception as e:
                print(f"Error processing {entity_name}: {e}")
                writer.writerow([entity_name, entity_type, "Error"] + chunk_ids)

    print("系统属性添加完成！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add System Category to Entities CSV")
    parser.add_argument("--input", required=True, help="Input CSV file path")
    parser.add_argument("--output", required=True, help="Output CSV file path")
    args = parser.parse_args()
    run_system_category_labeling(args.input, args.output)
