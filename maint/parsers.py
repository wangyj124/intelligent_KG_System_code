"""
parsers.py —— LLM 输出文本解析模块

职责：
    将大模型返回的非结构化文本解析为结构化的 Python 对象，
    供 extract_entities.py 和 extract_relations.py 调用。

对外接口：
    parse_entities(text) -> list[dict]
        输入：LLM 返回的实体文本字符串，每行格式为：
              "实体名称: <名称>, 实体类别: <类别>"
        输出：实体字典列表，每项格式为：
              {"entity_name": str, "entity_type": str}

    parse_relations_second(text) -> list[dict]
        输入：LLM 返回的关系文本字符串，每行格式为：
              "<实体1, 关系类型, 具体动词, 实体2>"
        输出：关系字典列表，每项格式为：
              {"entity1": str, "relation_type": str, "verb": str, "entity2": str}

注意：
    解析过程对单行格式错误容忍（跳过无法解析的行），不会整体中断。
"""


def parse_entities(text):
    """
    解析 LLM 返回的实体识别结果文本为结构化列表。

    输入文本格式（每行一个实体）：
        实体名称: 燃烧室, 实体类别: 系统
        实体名称: 火焰筒, 实体类别: 部件
        ...

    参数：
        text : LLM 返回的原始字符串

    返回：
        list[dict]，格式为：
        [
            {"entity_name": "燃烧室", "entity_type": "系统"},
            {"entity_name": "火焰筒", "entity_type": "部件"},
            ...
        ]
    """
    entities = []
    lines = text.strip().split('\n')
    for line in lines:
        # 只处理同时包含两个关键字段的行，过滤无关输出
        if "实体名称" in line and "实体类别" in line:
            try:
                # 以逗号为分隔符拆分，取第一段提取名称，取第二段提取类别
                name = line.split("实体名称:")[1].split(",")[0].strip()
                etype = line.split("实体类别:")[1].strip()
                entities.append({"entity_name": name, "entity_type": etype})
            except Exception:
                # 单行解析失败时静默跳过，不中断整体流程
                continue
    return entities


def parse_relations_second(text):
    """
    解析 LLM 返回的关系抽取结果文本（四元组格式）为结构化列表。

    输入文本格式（每行一个关系，尖括号包裹，逗号分隔）：
        <火焰筒, 发生, 出现, 裂纹>
        <热疲劳, 引起, 导致, 裂纹>
        ...

    参数：
        text : LLM 返回的原始字符串

    返回：
        list[dict]，格式为：
        [
            {
                "entity1": "火焰筒",        # 头实体
                "relation_type": "发生",    # 关系类型（来自预定义的12种）
                "verb": "出现",             # 原文中的具体动词
                "entity2": "裂纹"           # 尾实体
            },
            ...
        ]

    注意：
        严格要求四元组（逗号分隔恰好 4 段），不足或超出的行将被跳过。
    """
    relations = []
    lines = text.strip().split('\n')
    for line in lines:
        line = line.strip()
        # 只处理以尖括号包裹的行
        if line.startswith('<') and line.endswith('>'):
            try:
                # 去除首尾尖括号后按逗号拆分
                parts = [p.strip() for p in line[1:-1].split(',')]
                # 严格要求恰好 4 个字段：实体1, 关系类型, 动词, 实体2
                if len(parts) == 4:
                    relations.append({
                        "entity1": parts[0],
                        "relation_type": parts[1],
                        "verb": parts[2],
                        "entity2": parts[3]
                    })
            except Exception:
                # 单行解析失败时静默跳过
                continue
    return relations
