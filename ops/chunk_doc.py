"""
chunk_doc.py —— 文档读取与文本分块模块（ops 版）

职责：
    读取各类格式的原始文档，将其切分为带结构标注的文本块（chunks），
    作为后续实体识别和关系抽取的输入单元。

与 maint/chunk_doc.py 的区别：
    maint 版本：支持双列中英对照表专用模式 + 通用降级模式，逻辑较复杂。
    ops  版本：仅保留通用结构解析（extract_structure_and_chunk），
              去除了双列对照表检测逻辑，适合运营域文档（无双列对照格式）。

输入（process_single_document_flow）：
    input_file_path (str) : 原始文档路径，支持以下格式：
                            - .docx（Word 文档，读取所有段落文本）
                            - .xlsx / .xls（Excel 表格，逐 Sheet 读取）
                            - .md / .txt（纯文本，UTF-8 / GBK 自动回退）
    chunk_size      (int) : 每个文本块的目标字符数，默认 500

输出（process_single_document_flow）：
    list[dict]，每个 dict 为一个文本块，格式：
    {
        "id"           : int,  # 块的全局递增序号（从 0 开始）
        "chunk_name"   : str,  # 文档名称（不含扩展名）
        "content"      : str,  # 文本块内容
        "chapter"      : str,  # 一级标题（对应章，无则为 "全局概览"）
        "section"      : str,  # 二级标题（对应节，无则为 "无"）
        "subsection"   : str,  # 三级标题（对应子节，无则为 "无"）
        "section_path" : str,  # 层级路径，如 "第一章/1.1/概述"
        "source_file"  : str   # 原始文件名（含扩展名）
    }
    文档内容为空时返回 []。

结构解析支持的标题格式：
    1. Markdown 标题（# / ## / ###）
    2. 传统中文章节（第X章）
    3. 数字编号（1 / 1.1 / 1.1.1，行长度 < 50 防止误判正文）
    4. 无结构纯文本（整体作为一个 section 处理）

二次开发提示：
    - 调整分块大小：修改 chunk_size 参数（pipeline_manager 中默认为 500）
    - 新增文件格式：在 load_single_file() 中添加对应的 elif 分支
"""

import os
import json
import re
import argparse
from utils import save_json
import docx
import pandas as pd


# ================= 1. 文件读取模块 =================

def read_docx(file_path):
    """
    读取 Word (.docx) 文件，提取所有段落文本。

    参数：
        file_path (str) : .docx 文件路径

    返回：
        str : 所有非空段落文本，行间以 '\\n' 分隔；读取失败时返回 ""

    说明：
        ops 版本为简化读取，不做双列对照表检测，所有段落内容全部保留。
    """
    try:
        doc = docx.Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
        return '\n'.join(full_text)
    except Exception as e:
        print(f" 读取 Word 文件失败: {e}")
        return ""


def read_excel(file_path):
    """
    读取 Excel 文件（.xlsx / .xls），逐 Sheet 提取文本。

    参数：
        file_path (str) : Excel 文件路径

    返回：
        str : 所有 Sheet 的文本内容，每 Sheet 以 "### Sheet: <名称>" 开头；
              读取失败时返回 ""
    """
    try:
        dfs = pd.read_excel(file_path, sheet_name=None, header=None)
        full_text = []
        for sheet_name, df in dfs.items():
            full_text.append(f"### Sheet: {sheet_name}")
            df = df.fillna("")
            for _, row in df.iterrows():
                row_text = " ".join([str(cell).strip() for cell in row if str(cell).strip()])
                if row_text:
                    full_text.append(row_text)
        return '\n'.join(full_text)
    except Exception as e:
        print(f" 读取 Excel 文件失败: {e}")
        return ""


def load_single_file(file_path):
    """
    根据文件扩展名分发到对应读取函数，返回文件名和文本内容。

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
    content = ""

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
            # UTF-8 失败时回退 GBK（适用于老旧中文 Windows 文件）
            with open(file_path, 'r', encoding='gbk') as f:
                content = f.read()
    else:
        print(f" 不支持的文件格式: {ext}")
        return "", ""

    # 获取文件名（不含后缀），作为 chunk_name 字段的值
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    return file_name, content


# ================= 2. 文本解析核心逻辑 =================

def find_next_punctuation(text, start_pos):
    """
    从 start_pos 向后查找最近的标点或空白符位置，用于智能切块时避免在词中间截断。

    参数：
        text      (str) : 待搜索文本
        start_pos (int) : 开始查找的位置

    返回：
        int : 找到的标点位置 +1；最大向后查找 100 个字符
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

    参数：
        text (str) : 待判断文本
        pos  (int) : 当前截断位置

    返回：
        bool : True 表示当前位置处于词中间，需要延伸
    """
    if pos >= len(text):
        return False
    char = text[pos]
    return ('\u4e00' <= char <= '\u9fff') or ('a' <= char.lower() <= 'z') or ('0' <= char <= '9')


def smart_chunk(text, chunk_size):
    """
    对单段文本按 chunk_size 进行智能切块，在目标长度处自动延伸到最近标点。

    参数：
        text       (str) : 待切块的纯文本
        chunk_size (int) : 目标块大小（字符数）

    返回：
        list[str] : 切块后的文本列表；长度不超过 chunk_size 时返回单元素列表
    """
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text) and should_extend_chunk(text, end):
            end = find_next_punctuation(text, end)
        chunks.append(text[start:end])
        start = end
    return chunks


def extract_structure_and_chunk(text, chunk_size):
    """
    通用智能结构解析，兼容 Markdown 标题、中文章节、数字编号及无结构纯文本。

    支持的标题格式（按优先级检测）：
        1. Markdown 标题（# / ## / ###）
        2. 传统中文章节（第X章）
        3. 数字编号（1 / 1.1 / 1.1.1，行长度 < 50 防止误判正文）
        4. 无结构纯文本（整体作为 "全局概览" 处理）

    参数：
        text       (str) : 待解析的文档全文
        chunk_size (int) : 目标块大小（字符数）

    返回：
        list[dict]，每项格式：
        {
            "content"      : str,  # 文本块内容
            "chapter"      : str,  # 一级标题（h1）
            "section"      : str,  # 二级标题（h2，无则为 "无"）
            "subsection"   : str,  # 三级标题（h3，无则为 "无"）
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
            if len(sc.strip()) > 5:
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

        # 3. 数字编号标题（行长 < 50 防止误判正文）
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

        # 非标题行且缓冲区超过 chunk_size 时提前切块
        if not is_header and current_len >= chunk_size:
            save_buffer(current_buffer, current_h1, current_h2, current_h3)
            current_buffer = []
            current_len = 0

    save_buffer(current_buffer, current_h1, current_h2, current_h3)
    return chunks


# ================= 3. 主处理流程 =================

def process_single_document_flow(input_file_path: str, chunk_size: int):
    """
    单文档完整处理流程：读取文件 → 通用结构解析 → 切块 → 返回 chunks 列表。
    由 ops/pipeline_manager.py 的 Step 1 调用。

    输入：
        input_file_path (str) : 原始文档路径（.docx / .xlsx / .xls / .md / .txt）
        chunk_size      (int) : 目标块大小（字符数），默认 500

    输出：
        list[dict]，每个 dict 为一个文本块，格式：
        {
            "id"           : int,  # 块的全局递增序号（从 0 开始）
            "chunk_name"   : str,  # 文档名称（不含扩展名）
            "content"      : str,  # 文本块内容
            "chapter"      : str,  # 一级标题
            "section"      : str,  # 二级标题
            "subsection"   : str,  # 三级标题
            "section_path" : str,  # 层级路径字符串
            "source_file"  : str   # 原始文件名（含扩展名）
        }
        文档内容为空时返回 []。
    """
    doc_name, content = load_single_file(input_file_path)

    if not content:
        print("内容为空，跳过处理。")
        return []

    # ops 版本固定使用通用结构解析，不检测双列对照表
    raw_chunks = extract_structure_and_chunk(content, chunk_size)
    all_chunks = []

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
    parser = argparse.ArgumentParser(description='单个文档分块处理工具 (支持 md, docx, xlsx)')
    parser.add_argument('--input', '-i', required=True, help='输入文件的完整路径')
    parser.add_argument('--output', '-o', required=True, help='输出 JSON 文件路径')
    parser.add_argument('--chunk_size', '-s', type=int, default=500, help='分块大小（字符数）')
    args = parser.parse_args()

    chunks = process_single_document_flow(args.input, args.chunk_size)
    if chunks:
        save_json(chunks, args.output)
        print(f" 分块完成，共 {len(chunks)} 个文本块，已保存到 {args.output}")
    else:
        print(" 未生成任何分块结果")


if __name__ == "__main__":
    main()
