"""
chunk_doc.py —— 文档读取与文本分块模块

职责：
    读取各类格式的原始文档，并将其切分为带结构标注的文本块（chunks），
    作为后续实体识别和关系抽取的输入单元。

输入（process_single_document_flow）：
    input_file_path (str) : 原始文档路径，支持以下格式：
                            - .docx（Word 文档，自动检测双列对照表结构）
                            - .xlsx / .xls（Excel 表格，逐 Sheet 读取）
                            - .md / .txt（纯文本，UTF-8 / GBK 自动回退）
    chunk_size      (int) : 每个文本块的目标字符数，默认 500

输出（process_single_document_flow）：
    list[dict]，每个 dict 为一个文本块，格式如下：
    {
        "id"           : int,   # 块的全局递增序号（从 0 开始）
        "chunk_name"   : str,   # 文档名称（不含扩展名）
        "content"      : str,   # 文本块内容
        "chapter"      : int|str,  # 章编号（专用模式为整数，通用模式为标题字符串）
        "section"      : int|str,  # 节编号
        "subsection"   : int|str,  # 子节编号
        "section_path" : str,   # 层级路径，如 "1.2.3" 或 "第一章/1.1/概述"
        "source_file"  : str    # 原始文件名（含扩展名）
    }
    若文档内容为空则返回 []。

解析模式说明：
    ┌──────────────┬───────────────────────────────────────────────────────┐
    │ 模式         │ 触发条件                                               │
    ├──────────────┼───────────────────────────────────────────────────────┤
    │ 专用双列模式  │ docx 中检测到双列中英对照表（右列中文占比 < 15%）     │
    │              │ 章节结构：第X章 + 数字小节（1.1 / 1.1.1）             │
    ├──────────────┼───────────────────────────────────────────────────────┤
    │ 通用降级模式  │ 其他所有情况（一般 docx / md / txt / xlsx）           │
    │              │ 章节结构：Markdown标题 / 中文章节 / 数字编号 / 纯文本 │
    └──────────────┴───────────────────────────────────────────────────────┘

二次开发提示：
    - 调整分块大小：修改 chunk_size 参数（pipeline_manager 中默认为 500）
    - 新增文件格式：在 load_single_file() 中添加对应的 elif 分支
    - 修改中文过滤阈值：调整 ZH_CHAR_RATIO（当前为 0.2）
    - 修改双列检测阈值：调整 _detect_bilingual_table() 中的 0.15 阈值
"""

import os
import json
import re
import argparse
from utils import save_json
import docx
import pandas as pd

# ── 常量 ────────────────────────────────────────────────────────────
# 最低中文字符占比（低于此值的行视为无意义，在专用模式下被过滤）
ZH_CHAR_RATIO = 0.2
# 私用区 Unicode 字符正则（Word 中常见的乱码字符，读取时清除）
PRIVATE_USE_RE = re.compile(r'[\uf000-\uf8ff]')
# 数字小节编号正则，如 "1.2" "3.4.5"
SECTION_PAT = re.compile(r'^(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\s*(.*)')


# ═══════════════════════════════════════════════════════════════════
# 1. 文件读取模块
# ═══════════════════════════════════════════════════════════════════

def _is_meaningful_zh_line(text: str) -> bool:
    """
    判断一行文本是否包含足够比例的中文字符。
    用于专用模式下过滤英文行、空行等无效内容。

    参数：
        text (str) : 待判断文本

    返回：
        bool : 中文字符占比 >= ZH_CHAR_RATIO（0.2）时返回 True
    """
    if not text:
        return False
    zh_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    return zh_chars / len(text) >= ZH_CHAR_RATIO


def _clean_cell(text: str) -> str:
    """
    清洗单元格文本：
    1. 去除私用区 Unicode 乱码字符
    2. 将单元格内的换行符替换为空格
    3. 合并多个连续空格为单个空格

    参数：
        text (str) : 原始单元格文本

    返回：
        str : 清洗后的文本
    """
    text = PRIVATE_USE_RE.sub('', text)
    text = text.replace('\n', ' ').strip()
    text = re.sub(r' {2,}', ' ', text)
    return text


def _detect_bilingual_table(table) -> bool:
    """
    检测一张表是否为双列中英对照表。
    策略：采样前 5 行，统计右列整体中文字符占比，低于 15% 则判定为对照表。

    触发此检测的场景：涉及设备手册的 docx 文件，常见"中文|英文"两列对照格式。

    参数：
        table : python-docx Table 对象

    返回：
        bool : True 表示判定为双列中英对照表
    """
    if not table.rows:
        return False
    # 仅采样前 5 行，兼顾效率与准确性
    sample_rows = list(table.rows)[:5]
    right_texts = []
    for row in sample_rows:
        if len(row.cells) == 2:
            right_texts.append(_clean_cell(row.cells[1].text))
    if not right_texts:
        return False
    combined = ''.join(right_texts)
    if not combined:
        return False
    zh_count = len(re.findall(r'[\u4e00-\u9fff]', combined))
    # 右列中文占比低于 15% → 判定为英文列 → 整表为双列对照表
    return (zh_count / len(combined)) < 0.15


def read_docx(file_path: str) -> str:
    """
    读取 .docx 文件，自动检测文档结构并选择读取模式。

    [专用模式] 检测到双列中英对照表时：
        - 只取左列（中文列），过滤右列（英文）
        - 对每行做中文占比过滤，丢弃非中文行
        - 跳过 QAG INDEX 等元数据行

    [降级模式] 未检测到双列对照表时（一般 docx）：
        - 读取所有段落文本，不做中文占比过滤
        - 表格所有列内容均保留
        - 保留段落与表格的文档原始顺序

    参数：
        file_path (str) : .docx 文件路径

    返回：
        str : 提取后的纯文本，行间以 '\n' 分隔；读取失败时返回 ""
    """
    try:
        doc = docx.Document(file_path)
    except Exception as e:
        print(f" 读取 Word 文件失败: {e}")
        return ""

    # 检测文档中是否存在任意一张双列对照表
    # 判断条件：表格行数 > 0，且前3行均为2列，且右列中文占比低于阈值
    is_bilingual = any(
        len(list(t.rows)) > 0 and
        all(len(row.cells) == 2 for row in list(t.rows)[:3]) and
        _detect_bilingual_table(t)
        for t in doc.tables
    )

    if is_bilingual:
        return _read_docx_bilingual(doc)
    else:
        return _read_docx_general(doc)


def _read_docx_bilingual(doc) -> str:
    """
    专用模式读取：适用于双列中英对照表结构的 docx（如设备手册）。
    只保留左列（中文），过滤右列（英文）及无效行。

    过滤规则：
        - 右列中文占比 < 15%：仅取左列；否则合并左右列
        - 跳过以 "QAG" 开头的元数据行
        - 跳过纯图注行（如 "图 1："）
        - 跳过中文占比不足 ZH_CHAR_RATIO 的行

    参数：
        doc : python-docx Document 对象

    返回：
        str : 提取后的中文文本，行间以 '\n' 分隔
    """
    lines = []

    for table in doc.tables:
        for row in table.rows:
            cells = row.cells
            if not cells:
                continue

            if len(cells) == 2:
                right_text = _clean_cell(cells[1].text)
                right_zh = len(re.findall(r'[\u4e00-\u9fff]', right_text))
                right_ratio = right_zh / len(right_text) if right_text else 0
                # 右列英文为主：只取左列；右列中文为主：合并两列
                text = (_clean_cell(cells[0].text) if right_ratio < 0.15
                        else _clean_cell(cells[0].text) + ' ' + right_text)
            else:
                # 非双列行：所有单元格拼接
                text = ' '.join(_clean_cell(c.text) for c in cells if _clean_cell(c.text))

            if not text:
                continue
            if text.upper().startswith('QAG'):   # 跳过 QAG INDEX 元数据
                continue
            if re.match(r'^图\s*\d+\s*[：:]\s*$', text):  # 跳过纯图注
                continue
            if not _is_meaningful_zh_line(text):  # 跳过非中文行
                continue
            lines.append(text)

    # 段落文本也做中文占比过滤
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if not _is_meaningful_zh_line(text):
            continue
        lines.append(text)

    return '\n'.join(lines)


def _read_docx_general(doc) -> str:
    """
    降级模式读取：适用于一般结构的 docx 文档。
    按文档原始顺序读取段落和表格，不做中文过滤。

    实现说明：
        python-docx 的 doc.paragraphs 和 doc.tables 是分离的列表，
        无法直接按文档顺序交替读取。通过遍历 document body 的 XML 子元素
        来还原段落与表格的原始顺序。

    参数：
        doc : python-docx Document 对象

    返回：
        str : 所有段落和表格内容，行间以 '\n' 分隔
    """
    lines = []

    for child in doc.element.body:
        # 去掉 XML 命名空间前缀，取本地标签名
        tag = child.tag.split('}')[-1]

        if tag == 'p':
            # 段落节点
            para = docx.text.paragraph.Paragraph(child, doc)
            text = para.text.strip()
            if text:
                lines.append(text)

        elif tag == 'tbl':
            # 表格节点：所有行、所有列拼接为一行
            table = docx.table.Table(child, doc)
            for row in table.rows:
                cells = row.cells
                row_text = ' '.join(
                    _clean_cell(c.text) for c in cells if _clean_cell(c.text)
                )
                if row_text:
                    lines.append(row_text)

    return '\n'.join(lines)


def read_excel(file_path: str) -> str:
    """
    读取 Excel 文件（.xlsx / .xls），逐 Sheet 提取文本。

    处理方式：
        - 读取所有 Sheet，每 Sheet 以 "### Sheet: <名称>" 开头
        - 空单元格填充为空字符串，逐行拼接非空单元格
        - 过滤全空行

    参数：
        file_path (str) : Excel 文件路径

    返回：
        str : 所有 Sheet 的文本内容；读取失败时返回 ""
    """
    try:
        # sheet_name=None 读取所有 Sheet，header=None 不将首行视为列名
        dfs = pd.read_excel(file_path, sheet_name=None, header=None)
        full_text = []
        for sheet_name, df in dfs.items():
            full_text.append(f"### Sheet: {sheet_name}")
            df = df.fillna("")
            for _, row in df.iterrows():
                row_text = " ".join(
                    [str(cell).strip() for cell in row if str(cell).strip()]
                )
                if row_text:
                    full_text.append(row_text)
        return '\n'.join(full_text)
    except Exception as e:
        print(f" 读取 Excel 文件失败: {e}")
        return ""


def load_single_file(file_path: str):
    """
    根据文件扩展名分发到对应读取函数，返回文件名和文本内容。

    支持格式：
        .docx           → read_docx()
        .xlsx / .xls    → read_excel()
        .md / .txt      → 直接读取，UTF-8 失败时回退 GBK

    参数：
        file_path (str) : 文件完整路径

    返回：
        (file_name, content) : (str, str)
            file_name : 不含扩展名的文件名
            content   : 提取的文本内容；不支持的格式返回 ("", "")
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    print(f"正在读取文件: {file_path} ...")

    if ext == '.docx':
        content = read_docx(file_path)
    elif ext in ['.xlsx', '.xls']:
        content = read_excel(file_path)
    elif ext in ['.md', '.txt']:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            # UTF-8 解码失败时尝试 GBK（适用于老旧中文 Windows 文件）
            with open(file_path, 'r', encoding='gbk') as f:
                content = f.read()
    else:
        print(f" 不支持的文件格式: {ext}")
        return "", ""

    file_name = os.path.splitext(os.path.basename(file_path))[0]
    return file_name, content


# ═══════════════════════════════════════════════════════════════════
# 2. 文本解析核心逻辑（双模式）
# ═══════════════════════════════════════════════════════════════════

def find_next_punctuation(text, start_pos):
    """
    从 start_pos 向后查找最近的标点或空白符位置，用于智能切块时避免在词中间截断。

    查找字符集：'.。!！?？;；:：,，、 \\t\\n\\r'
    最大查找范围：100 个字符，超出则直接返回 start_pos。

    参数：
        text      (str) : 待搜索文本
        start_pos (int) : 开始查找的位置

    返回：
        int : 找到的标点位置 +1（即截断点的下一个字符索引）
    """
    punctuations = '.。!！?？;；:：,，、 \t\n\r'
    max_extend = 100
    end_pos = min(start_pos + max_extend, len(text))
    for i in range(start_pos, end_pos):
        if i >= len(text) or text[i] in punctuations:
            return i + 1
    return start_pos


def should_extend_chunk(text, pos):
    """
    判断是否需要延伸当前文本块的截断位置，避免在词中间截断。

    规则：若 pos 处字符为中文、英文字母或数字，则说明当前处于词中间，需要延伸。

    参数：
        text (str) : 待判断文本
        pos  (int) : 当前截断位置

    返回：
        bool : True 表示需要延伸截断位置
    """
    if pos >= len(text):
        return False
    char = text[pos]
    return ('\\u4e00' <= char <= '\\u9fff') or ('a' <= char.lower() <= 'z') or ('0' <= char <= '9')


def smart_chunk(text, chunk_size):
    """
    对单段文本按 chunk_size 进行智能切块。
    在目标长度处自动延伸到最近的标点符号，避免词语被截断。

    参数：
        text       (str) : 待切块的纯文本
        chunk_size (int) : 目标块大小（字符数）

    返回：
        list[str] : 切块后的文本列表；若文本长度 <= chunk_size 则返回单元素列表
    """
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # 若截断点处于词中间，延伸到最近标点
        if end < len(text) and should_extend_chunk(text, end):
            end = find_next_punctuation(text, end)
        chunks.append(text[start:end])
        start = end
    return chunks


# ── 专用模式：章节解析辅助函数 ──────────────────────────────────

def extract_chapter_number(text):
    """
    从文本中提取"第X章"的章编号，支持中文数字和阿拉伯数字。

    示例：
        "第三章 燃烧室" → 3
        "第12章 维修"   → 12

    参数：
        text (str) : 包含章标题的文本

    返回：
        int : 章编号；无法识别时返回 0
    """
    chapter_pattern = re.compile(
        r"第\s*([一二三四五六七八九十0-9]+(?:\s+[一二三四五六七八九十0-9]+)*)\s*章"
    )
    match = chapter_pattern.search(text)
    if not match:
        return 0
    chapter_text = match.group(1).strip().replace(" ", "")
    if chapter_text.isdigit():
        return int(chapter_text)
    chinese_numbers = {
        "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
        "六": 6, "七": 7, "八": 8, "九": 9, "十": 10
    }
    if len(chapter_text) == 2 and chapter_text.endswith("十"):
        return chinese_numbers.get(chapter_text[0], 0) * 10
    if len(chapter_text) == 2 and chapter_text.startswith("十"):
        return 10 + chinese_numbers.get(chapter_text[1], 0)
    if len(chapter_text) == 3 and "十" in chapter_text:
        tens = chinese_numbers.get(chapter_text[0], 0) * 10
        ones = chinese_numbers.get(chapter_text[2], 0)
        return tens + ones
    return chinese_numbers.get(chapter_text, 0)


def extract_section_info(text):
    """
    从文本中提取数字小节编号，返回三级元组。

    示例：
        "3.4.5 密封检查" → (3, 4, 5)
        "2.1 拆卸步骤"   → (2, 1, 0)
        "无编号文本"      → (0, 0, 0)

    参数：
        text (str) : 包含小节编号的文本

    返回：
        tuple[int, int, int] : (章号, 节号, 子节号)
    """
    match = re.search(r'(\d{1,2})\s*\.\s*(\d{1,2})\s*\.\s*(\d{1,2})(?=\s|$)', text)
    if match:
        return (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    match = re.search(r'(\d{1,2})\s*\.\s*(\d{1,2})(?=\s|$)', text)
    if match:
        return (int(match.group(1)), int(match.group(2)), 0)
    return (0, 0, 0)


def split_by_chapters(text):
    """
    将文本按"第X章"切分为章列表。

    参数：
        text (str) : 文档全文

    返回：
        list[dict]，每项格式：
        {
            "chapter_number" : int,  # 章编号（0 表示章前内容）
            "content"        : str,  # 该章的完整文本
            "start_pos"      : int   # 在全文中的起始字符位置
        }
    """
    chapters = []
    chapter_pattern = re.compile(
        r"第\s*(?:[一二三四五六七八九十0-9]\s*)+\s*章(?=\s|$)"
    )
    chapter_positions = []
    for match in chapter_pattern.finditer(text):
        chapter_number = extract_chapter_number(match.group())
        if chapter_number > 0:
            chapter_positions.append((match.start(), chapter_number))
    chapter_positions.sort()

    for i, (start_pos, chapter_number) in enumerate(chapter_positions):
        end_pos = (chapter_positions[i + 1][0]
                   if i + 1 < len(chapter_positions) else len(text))
        chapters.append({
            "chapter_number": chapter_number,
            "content": text[start_pos:end_pos],
            "start_pos": start_pos
        })

    # 若章前有内容（如封面、目录），作为第 0 章保存
    if chapter_positions and chapter_positions[0][0] > 0:
        chapters.insert(0, {
            "chapter_number": 0,
            "content": text[0:chapter_positions[0][0]],
            "start_pos": 0
        })
    elif not chapter_positions:
        # 文档中无章节标识，整体作为第 0 章
        chapters.append({
            "chapter_number": 0,
            "content": text,
            "start_pos": 0
        })
    return chapters


def split_chapter_by_sections(chapter_info, chunk_size):
    """
    将单章内容按数字小节进一步切分，并对每段执行 smart_chunk。

    参数：
        chapter_info (dict) : split_by_chapters 返回的章信息字典
        chunk_size   (int)  : 目标块大小

    返回：
        list[dict]，每项格式：
        {
            "content"  : str,            # 文本块内容
            "section"  : tuple(int,int,int),  # (章号, 节号, 子节号)
            "abs_pos"  : int             # 在全文中的绝对字符位置
        }
    """
    chapter_number = chapter_info["chapter_number"]
    chapter_content = chapter_info["content"]
    chapter_start = chapter_info["start_pos"]
    chunks = []
    last_index = 0
    current_section = (chapter_number, 0, 0)
    section_pattern = re.compile(
        r'(\d{1,2})\s*\.\s*(\d{1,2})(?:\s*\.\s*\d{1,2})?(?=\s|$)'
    )

    for match in section_pattern.finditer(chapter_content):
        start_pos = match.start()
        section_info = extract_section_info(match.group())
        if section_info[0] == chapter_number:
            # 将上一节的内容切块
            segment = chapter_content[last_index:start_pos]
            for sc in smart_chunk(segment, chunk_size):
                chunks.append({
                    "content": sc,
                    "section": current_section,
                    "abs_pos": chapter_start + last_index
                })
            current_section = section_info
            last_index = start_pos

    # 处理最后一节的剩余内容
    for sc in smart_chunk(chapter_content[last_index:], chunk_size):
        chunks.append({
            "content": sc,
            "section": current_section,
            "abs_pos": chapter_start + last_index
        })
    return chunks


# ── 降级模式：通用结构解析 ──────────────────────────────────────

def extract_structure_and_chunk(text, chunk_size):
    """
    通用智能结构解析，适用于一般 docx / md / txt / xlsx 文档。
    按文档的标题层级切分内容，并对每段执行 smart_chunk。

    支持的标题格式（按优先级检测）：
        1. Markdown 标题（# / ## / ###）
        2. 传统中文章节（第X章）
        3. 数字编号（1 / 1.1 / 1.1.1，行长度 < 50 防止误判正文）
        4. 无结构纯文本（整体作为一个 section 处理）

    参数：
        text       (str) : 待解析的文档全文
        chunk_size (int) : 目标块大小（字符数）

    返回：
        list[dict]，每项格式：
        {
            "content"      : str,  # 文本块内容
            "chapter"      : str,  # 一级标题（对应 h1）
            "section"      : str,  # 二级标题（对应 h2，无则为 "无"）
            "subsection"   : str,  # 三级标题（对应 h3，无则为 "无"）
            "section_path" : str   # 层级路径，如 "第一章/1.1/概述"
        }
    """
    lines = text.split('\n')
    current_h1 = "全局概览"
    current_h2 = "无"
    current_h3 = "无"
    chunks = []
    current_buffer = []
    current_len = 0

    def save_buffer(buffer, h1, h2, h3):
        """将当前缓冲区的内容切块后追加到 chunks 列表。"""
        if not buffer:
            return
        merged_text = '\n'.join(buffer).strip()
        if not merged_text:
            return
        for sc in smart_chunk(merged_text, chunk_size):
            if len(sc.strip()) > 5:  # 过滤极短块（少于 5 字符）
                path_parts = [p for p in [h1, h2, h3] if p != "无"]
                section_path = "/".join(path_parts) if path_parts else "全局概览"
                chunks.append({
                    "content": sc,
                    "chapter": h1,
                    "section": h2,
                    "subsection": h3,
                    "section_path": section_path
                })

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue

        is_header = False

        # 1. Markdown 标题（# / ## / ###）
        md_match = re.match(r'^(#{1,3})\s+(.+)$', line_stripped)
        if md_match:
            level = len(md_match.group(1))
            title = md_match.group(2).strip()
            save_buffer(current_buffer, current_h1, current_h2, current_h3)
            current_buffer = []
            current_len = 0
            if level == 1:
                current_h1 = title
                current_h2, current_h3 = "无", "无"
            elif level == 2:
                current_h2 = title
                current_h3 = "无"
            else:
                current_h3 = title
            is_header = True

        # 2. 传统中文章节（第X章）
        elif re.match(r'^(第\s*[一二三四五六七八九十0-9]+\s*章)', line_stripped):
            save_buffer(current_buffer, current_h1, current_h2, current_h3)
            current_buffer = []
            current_len = 0
            current_h1 = line_stripped
            current_h2, current_h3 = "无", "无"
            is_header = True

        # 3. 数字编号标题（限制行长 < 50，防止误将长正文句子识别为标题）
        elif len(line_stripped) < 50:
            num_match = re.match(r'^(\d+(?:\.\d+){0,2})\s*([\u4e00-\u9fa5A-Za-z]+.*)$', line_stripped)
            if num_match:
                level_str = num_match.group(1)
                level = len(level_str.split('.'))
                save_buffer(current_buffer, current_h1, current_h2, current_h3)
                current_buffer = []
                current_len = 0
                if level == 1:
                    current_h1 = line_stripped
                    current_h2, current_h3 = "无", "无"
                elif level == 2:
                    current_h2 = line_stripped
                    current_h3 = "无"
                else:
                    current_h3 = line_stripped
                is_header = True

        current_buffer.append(line_stripped)
        current_len += len(line_stripped)

        # 非标题行且缓冲区超过 chunk_size 时，提前切块
        if not is_header and current_len >= chunk_size:
            save_buffer(current_buffer, current_h1, current_h2, current_h3)
            current_buffer = []
            current_len = 0

    # 处理最后一段缓冲区的剩余内容
    save_buffer(current_buffer, current_h1, current_h2, current_h3)
    return chunks


# ═══════════════════════════════════════════════════════════════════
# 3. 主处理流程（双模式分发）
# ═══════════════════════════════════════════════════════════════════

def process_single_document_flow(input_file_path: str, chunk_size: int):
    """
    单文档完整处理流程：读取文件 → 检测模式 → 切块 → 返回 chunks 列表。
    由 pipeline_manager.py 的 Step 1 调用。

    输入：
        input_file_path (str) : 原始文档路径（.docx / .xlsx / .xls / .md / .txt）
        chunk_size      (int) : 目标块大小（字符数），默认 500

    输出：
        list[dict]，每个 dict 为一个文本块，格式：
        {
            "id"           : int,   # 块的全局递增序号（从 0 开始）
            "chunk_name"   : str,   # 文档名称（不含扩展名）
            "content"      : str,   # 文本块内容
            "chapter"      : int|str,  # 章标识
            "section"      : int|str,  # 节标识
            "subsection"   : int|str,  # 子节标识
            "section_path" : str,   # 层级路径字符串
            "source_file"  : str    # 原始文件名（含扩展名）
        }
        文档内容为空时返回 []。
    """
    doc_name, content = load_single_file(input_file_path)

    if not content:
        print("内容为空，跳过处理。")
        return []

    ext = os.path.splitext(input_file_path)[1].lower()
    all_chunks = []

    # 判断是否走专用双列对照模式：仅对 docx 文件检测
    try:
        doc = docx.Document(input_file_path) if ext == '.docx' else None
    except Exception:
        doc = None

    use_bilingual_mode = (
        doc is not None and
        any(
            len(list(t.rows)) > 0 and
            all(len(row.cells) == 2 for row in list(t.rows)[:3]) and
            _detect_bilingual_table(t)
            for t in doc.tables
        )
    )

    print(f"解析模式：{'专用双列对照模式' if use_bilingual_mode else '通用降级模式'}")

    if use_bilingual_mode:
        # ── 专用模式：按"第X章"→ 数字小节两级切分 ──
        chapters = split_by_chapters(content)
        global_id = 0
        for chapter in chapters:
            for chunk in split_chapter_by_sections(chapter, chunk_size):
                s = chunk["section"]
                all_chunks.append({
                    "id": global_id,
                    "chunk_name": doc_name,
                    "content": chunk["content"],
                    "chapter": s[0],
                    "section": s[1],
                    "subsection": s[2],
                    "section_path": f"{s[0]}.{s[1]}.{s[2]}",
                    "source_file": os.path.basename(input_file_path)
                })
                global_id += 1
    else:
        # ── 降级模式：通用结构解析 ──
        raw_chunks = extract_structure_and_chunk(content, chunk_size)
        for global_id, chunk in enumerate(raw_chunks):
            all_chunks.append({
                "id": global_id,
                "chunk_name": doc_name,
                "content": chunk["content"],
                "chapter": chunk["chapter"],
                "section": chunk["section"],
                "subsection": chunk["subsection"],
                "section_path": chunk["section_path"],
                "source_file": os.path.basename(input_file_path)
            })

    return all_chunks


def main():
    parser = argparse.ArgumentParser(
        description='单个文档分块处理工具 (支持 md, docx, xlsx)'
    )
    parser.add_argument('--input', '-i', required=True,
                        help='输入文件的完整路径 (例如: data/myfile.docx)')
    parser.add_argument('--output', '-o', required=True,
                        help='输出 JSON 文件路径')
    parser.add_argument('--chunk_size', '-s', type=int, default=500,
                        help='分块大小（字符数）')
    args = parser.parse_args()

    if os.path.isdir(args.input):
        print(f" 错误: 输入路径 '{args.input}' 是文件夹，请提供具体文件路径。")
        return

    chunks = process_single_document_flow(args.input, args.chunk_size)

    if chunks:
        save_json(chunks, args.output)
        print(f" 文档分块完成，结果已保存到 {args.output}")
        print(f" 共生成 {len(chunks)} 个文本块")
    else:
        print(" 未生成任何分块结果")


if __name__ == "__main__":
    main()
