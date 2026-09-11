import json
import re
import torch
import numpy as np
import requests
from datetime import datetime
from collections import defaultdict
from neo4j import GraphDatabase
from elasticsearch import Elasticsearch
from sklearn.metrics.pairwise import cosine_similarity
from llm_caller_test_chat import call_llm, call_llm_stream
from config_loader import SETTINGS

# ================= 数据库连接处理类 =================
class Neo4jHandler:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def _parse_locations(self, locations_str: str):
        if not locations_str: return []
        try:
            locations_map = json.loads(locations_str)
            result = []
            for source_file, chunk_ids in locations_map.items():
                if isinstance(chunk_ids, list):
                    for cid in chunk_ids:
                        result.append({"source_file": source_file, "chunk_id": str(cid)})
            return result
        except:
            return []

    def find_entities_in_question(self, question):
        active_domain = SETTINGS.get("ACTIVE_DOMAIN_NAME", "ops")
        
        if active_domain == "maint":
            STOP_ENTITIES = {
                "燃气轮机", "燃机", "系统", "设备", "部件", "大修", "检修", "拆卸", "检查", "测量", "手册", "作业"
            }
        else:
            STOP_ENTITIES = {
                "燃气轮机", "燃机", "系统", "设备", "部件", "方法", "方案", "现象", "问题", "参数"
            }
        
        query = """
        MATCH (e:实体) 
        WHERE $question CONTAINS e.name 
        RETURN e.name as entity_name, e.locations as locations
        """
        entities = []
        with self.driver.session() as session:
            result = session.run(query, question=question)
            for record in result:
                e_name = record["entity_name"]
                if e_name in STOP_ENTITIES:
                    continue
                entities.append({
                    "entity_name": e_name,
                    "chunk_locations": self._parse_locations(record["locations"])
                })
        return entities

    def find_related_relations(self, entity_names):
        if not entity_names: return []
        query = """
        MATCH (h:实体)-[r]->(t:实体)
        WHERE h.name IN $names OR t.name IN $names
        RETURN h.name as head, type(r) as relation, t.name as tail
        LIMIT 100
        """
        relations = []
        with self.driver.session() as session:
            result = session.run(query, names=entity_names)
            for record in result:
                relations.append({
                    'head_entity': record['head'],
                    'relation': record['relation'],
                    'tail_entity': record['tail']
                })
        return relations
    
    def find_extended_entities(self, entity_names):
        if not entity_names: return []
        query = """
        MATCH (h:实体)-[]-(t:实体)
        WHERE h.name IN $names
        RETURN t.name as entity_name, t.locations as locations
        LIMIT 50
        """
        extended_entities = []
        with self.driver.session() as session:
            result = session.run(query, names=entity_names)
            for record in result:
                extended_entities.append({
                    "entity_name": record["entity_name"],
                    "chunk_locations": self._parse_locations(record["locations"])
                })
        return extended_entities

# ================= Elasticsearch 处理类 =================
class ESHandler:
    def __init__(self, hosts, http_auth, index_name, history_index_name="ops_chat_history", model_path=None):
        self.client = Elasticsearch(hosts=hosts, basic_auth=http_auth)
        self.index_name = index_name 
        self.history_index_name = history_index_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 双轨制支持 local 和 ollama
        self.embedding_type = None
        self.ollama_url = None
        self.ollama_model = None
        self.model = None
        self.tokenizer = None

        if isinstance(model_path, dict) and model_path.get("type") == "ollama": # Ollama 模式
            self.embedding_type = "ollama"
            base_url = model_path.get("base_url", "http://localhost:11434").rstrip("/")
            self.ollama_url = f"{base_url}/api/embeddings"
            self.ollama_model = model_path.get("model_name", "bge-m3:latest")
            print_log(f"ESHandler 初始化向量模型: Ollama ({self.ollama_model})")
        elif isinstance(model_path, dict) and model_path.get("type") == "openai_api": # OpenAI API 模式
            self.embedding_type = "openai_api"
            base_url = model_path.get("base_url", "").rstrip("/")
            self.openai_url = f"{base_url}/embeddings"
            self.openai_model = model_path.get("model_name", "bge-m3:latest")
            self.openai_api_key = model_path.get("api_key", "")
            print_log(f"ESHandler 初始化向量模型: OpenAI API ({self.openai_model})")
        elif model_path: # 如果是本地字符串路径
            self.embedding_type = "local"
            from transformers import AutoTokenizer, AutoModel
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModel.from_pretrained(model_path).to(self.device)
            self.model.eval()
            print_log(f"ESHandler 初始化向量模型: Local ({model_path})")

        self._check_and_create_history_index()

    def _check_and_create_history_index(self):
        if self.client.indices.exists(index=self.history_index_name): return
        mapping_body = {
            "mappings": {
                "properties": {
                    "conversation_id": { "type": "keyword" },
                    "turn_id": { "type": "integer" },
                    "question": { "type": "text", "analyzer": "standard" },
                    "answer": { "type": "text", "analyzer": "standard" },
                    "summary": { "type": "text", "analyzer": "standard" },
                    "referenced_global_ids": {"type": "keyword"},
                    "attribution_results": { "type": "nested" }, 
                    "unique_references": { "type": "nested" }, 
                    "timestamp": { "type": "date" }
                }
            }
        }
        self.client.indices.create(index=self.history_index_name, body=mapping_body)

    def encode_text(self, text):
        if not self.embedding_type: return None
        
        if self.embedding_type == "ollama":
            try:
                payload = {
                    "model": self.ollama_model,
                    "prompt": text
                }
                resp = requests.post(self.ollama_url, json=payload, timeout=10)
                resp.raise_for_status()
                embedding = resp.json().get("embedding")
                if embedding:
                    # 转为二维numpy数组以兼容下游的cosine_similarity(1, dim)
                    return np.array([embedding], dtype=np.float32)
                return None
            except Exception as e:
                print_log(f"Ollama 向量化失败: {e}")
                return None
        elif self.embedding_type == "openai_api": 
            try:
                headers = {
                    "Authorization": f"Bearer {self.openai_api_key}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": self.openai_model,
                    "input": text
                }
                resp = requests.post(self.openai_url, headers=headers, json=payload, timeout=10)
                resp.raise_for_status()
                
                data_list = resp.json().get("data", [])
                if data_list and len(data_list) > 0:
                    embedding = data_list[0].get("embedding")
                    if embedding:
                        return np.array([embedding], dtype=np.float32)
                return None
            except Exception as e:
                print_log(f"OpenAI API 向量化失败: {e}")
                return None
        else:
            # 本地Transformer逻辑
            inputs = self.tokenizer(text, padding=True, truncation=True, max_length=512, return_tensors='pt').to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state
            mask = inputs['attention_mask'].unsqueeze(-1).expand(embeddings.size()).float()
            sum_embeddings = torch.sum(embeddings * mask, 1)
            sum_mask = torch.clamp(mask.sum(1), min=1e-9)
            vec = sum_embeddings / sum_mask
            return torch.nn.functional.normalize(vec, p=2, dim=1).cpu().numpy()

    def retrieve_chunks_by_locations(self, chunk_locations):
        if not chunk_locations: return []
        seen = set()
        unique_locs = [loc for loc in chunk_locations if not (key := (loc["source_file"], str(loc["chunk_id"]))) in seen and not seen.add(key)]
        
        should_clauses = [{"bool": {"must": [{"term": {"chunk_id": int(loc["chunk_id"])}}, {"term": {"source_files": loc["source_file"]}}]}} for loc in unique_locs]

        try:
            response = self.client.search(index=self.index_name, body={"query": {"bool": {"should": should_clauses, "minimum_should_match": 1}}, "size": len(should_clauses)})
            return [{
                "id": str(hit['_source'].get('chunk_id', hit['_id'])),
                "source_file": hit['_source'].get('source_files', ''),
                "content": hit['_source'].get('text', hit['_source'].get('content', '')),
                "global_id": hit['_source'].get('global_id', ''),
                "embedding": hit['_source'].get('embedding', []),
                "section_path": hit['_source'].get('section_path', '') 
            } for hit in response['hits']['hits']]
        except Exception as e:
            print_log(f"ES检索出错: {e}"); return []


    def hybrid_search_maint(self, query_text: str, top_k=5):
        query_vec = self.encode_text(query_text)
        if query_vec is None: return []
        query_vec_list = query_vec[0].tolist()

        # 【修改点1】：将字段名对齐为你目前存入 ES 的真实字段（由 chunk_doc.py 产生）
        source_fields = [
            "source_files", "content", "text", "section_path", "chunk_id", "global_id", "embedding"
        ]

        try:
            # 1. 尝试原生的 RRF 检索
            body = {
                "size": top_k,
                "query": {
                    "multi_match": {
                        "query": query_text,
                        "fields": ["content^2", "text^2", "section_path"], # 【修改点2】
                        "type": "best_fields",
                    }
                },
                "knn": {
                    "field": "embedding",
                    "query_vector": query_vec_list,
                    "k": top_k,
                    "num_candidates": 50,
                },
                "rank": {"rrf": {"window_size": 10, "rank_constant": 60}},
                "_source": source_fields,
            }
            resp = self.client.search(index=self.index_name, body=body)
            return resp["hits"]["hits"]
        except Exception as e:
            # 2. 若 RRF 不支持，降级为 kNN 初筛 + BM25 重排
            knn_body = {
                "size": 50,
                "knn": {
                    "field": "embedding",
                    "query_vector": query_vec_list,
                    "k": 50,
                    "num_candidates": 100,
                },
                "_source": source_fields,
            }
            knn_resp = self.client.search(index=self.index_name, body=knn_body)
            knn_hits = knn_resp["hits"]["hits"]

            if not knn_hits: return []

            candidate_ids = [h["_id"] for h in knn_hits]
            bm25_body = {
                "size": top_k,
                "query": {
                    "bool": {
                        "must": {
                            "multi_match": {
                                "query": query_text,
                                "fields": ["content^2", "text^2", "section_path"], # 【修改点2】
                            }
                        },
                        "filter": {"ids": {"values": candidate_ids}},
                    }
                },
                "_source": source_fields,
            }
            try:
                bm25_resp = self.client.search(index=self.index_name, body=bm25_body)
                bm25_hits = bm25_resp["hits"]["hits"]
                bm25_ids = {h["_id"] for h in bm25_hits}
                for h in knn_hits:
                    if len(bm25_hits) >= top_k: break
                    if h["_id"] not in bm25_ids:
                        bm25_hits.append(h)
                return bm25_hits[:top_k]
            except Exception:
                return knn_hits[:top_k]

    def _get_last_turn_id(self, conversation_id):
        try:
            res = self.client.search(index=self.history_index_name, body={"query": {"term": {"conversation_id": conversation_id}}, "sort": [{"turn_id": "desc"}], "size": 1})
            return int(res['hits']['hits'][0]['_source']['turn_id']) if res['hits']['hits'] else 0
        except: return 0

    def get_latest_summary(self, conversation_id):
        try:
            res = self.client.search(index=self.history_index_name, body={"query": {"term": {"conversation_id": conversation_id}}, "sort": [{"turn_id": "desc"}], "size": 1})
            return res['hits']['hits'][0]['_source']['summary'] if res['hits']['hits'] else ""
        except: return ""

    def save_conversation(self, conversation_id, question, answer, summary, used_chunks=None):
        if not conversation_id: 
            return {"modified_answer": answer, "references": []}
            
        raw_attribution = []
        referenced_global_ids = []
        modified_answer = answer  
        unique_chunks_map = {}    
        local_id_counter = 1
        unique_references = []   
        temp_processed_list = [] 

        if answer and used_chunks and self.embedding_type:
            try:
                parts = re.split(r'([。！？；.!?;])', answer)
                sentences_with_punct = []
                for i in range(0, len(parts)-1, 2):
                    sentences_with_punct.append(parts[i] + parts[i+1])
                if len(parts) % 2 == 1:
                    sentences_with_punct.append(parts[-1])

                chunk_vecs = [np.array(c['embedding']) for c in used_chunks if 'embedding' in c and c['embedding']]
                
                if chunk_vecs:
                    chunk_matrix = np.vstack(chunk_vecs)
                    valid_gids = [c['global_id'] for c in used_chunks]
                    
                    for sent_full in sentences_with_punct:
                        sent_clean = sent_full.strip()
                        current_tag = None
                        
                        if len(sent_clean) >= 5:
                            sent_vec = self.encode_text(sent_clean)
                            if sent_vec is not None:
                                scores = cosine_similarity(sent_vec, chunk_matrix)[0]
                                best_idx = np.argmax(scores)
                                # 适当放宽阈值以适应文档碎片化
                                if scores[best_idx] > 0.55:
                                    gid = valid_gids[best_idx]
                                    if gid not in unique_chunks_map:
                                        unique_chunks_map[gid] = str(local_id_counter)
                                        local_id_counter += 1
                                        matched_chunk = next((c for c in used_chunks if c['global_id'] == gid), {})
                                        unique_references.append({
                                            "chunk_id": unique_chunks_map[gid],
                                            "content": matched_chunk.get('content', ''),
                                            "document_name": matched_chunk.get('source_file', ''),
                                            "section_path": matched_chunk.get('section_path', '')
                                        })
                                    
                                    current_tag = f" [chunk_id:{unique_chunks_map[gid]}]"
                                    referenced_global_ids.append(gid)
                                    raw_attribution.append({"sentence": sent_clean, "matched_global_id": gid, "score": float(scores[best_idx])})
                                else:
                                    raw_attribution.append({"sentence": sent_clean, "matched_global_id": None, "score": 0.0})
                        
                        temp_processed_list.append({"text": sent_full, "tag": current_tag})

                for i in range(len(temp_processed_list) - 1):
                    if temp_processed_list[i]["tag"] and temp_processed_list[i]["tag"] == temp_processed_list[i+1]["tag"]:
                        temp_processed_list[i]["tag"] = None

                modified_answer = "".join([(item["text"] + (item["tag"] if item["tag"] else "")) for item in temp_processed_list])

            except Exception as e:
                print_log(f"语义归因合并失败: {e}")
                modified_answer = answer

        turn_id = self._get_last_turn_id(conversation_id) + 1
        doc = {
            "conversation_id": str(conversation_id), 
            "turn_id": turn_id, 
            "question": question, 
            "answer": modified_answer, 
            "summary": summary,
            "referenced_global_ids": list(set(referenced_global_ids)), 
            "attribution_results": raw_attribution, 
            "unique_references": unique_references, 
            "timestamp": datetime.now().isoformat()
        }
        try:
            self.client.index(index=self.history_index_name, id=f"{conversation_id}_{turn_id}", document=doc)
        except Exception as e:
            print_log(f"ES 存储对话失败: {e}")

        return {
            "modified_answer": modified_answer,
            "references": unique_references
        }

    def get_conversation_history(self, conversation_id, limit=50):
        try:
            res = self.client.search(index=self.history_index_name, body={"query": {"term": {"conversation_id": conversation_id}}, "sort": [{"turn_id": "asc"}], "size": limit})
            return [hit['_source'] for hit in res['hits']['hits']]
        except: return []

    def delete_conversation(self, conversation_id):
        try:
            res = self.client.delete_by_query(index=self.history_index_name, body={"query": {"term": {"conversation_id": conversation_id}}})
            return res.get('deleted', 0)
        except Exception as e:
            return 0


def print_log(message: str):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{current_time}] {message}")

def filter_entities_by_llm(question, entity_names):
    if not entity_names: return []
    if len(entity_names) <= 3: return entity_names

    system_prompt = """你是一个专业的知识图谱实体筛选助手。
任务：请根据用户的问题，从提供的【候选实体列表】中，挑选出最核心、最相关、最有区分度的 3 到 5 个实体。
要求：
1. 必须优先选择包含了问题核心概念的专有名词。
2. 只允许返回一个 JSON 格式的字符串数组。
3. 绝对不要输出任何其他解释性文字，不要使用 Markdown 代码块。"""

    user_prompt = f"""问题：{question}\n候选实体列表：{json.dumps(entity_names, ensure_ascii=False)}"""
    
    try:
        print_log(f"正在请求大模型筛选实体... (候选数量: {len(entity_names)})")
        response = call_llm(user_prompt, system_prompt, stream=False)
        match = re.search(r'\[.*?\]', response, re.DOTALL)
        if match:
            json_str = match.group(0)
            selected_entities = json.loads(json_str)
            final_selection = [e for e in selected_entities if e in entity_names]
            if final_selection:
                print_log(f"大模型挑选出的核心实体: {final_selection}")
                return final_selection
    except Exception as e:
        print_log(f"LLM 实体筛选解析失败，回退到原始列表。错误: {e}")
        
    return entity_names

def count_chunk_occurrences(all_entities):
    chunk_count = defaultdict(int)
    for entity in all_entities:
        for loc in entity.get("chunk_locations", []):
            key = f"{loc['source_file']}::{loc['chunk_id']}"
            chunk_count[key] += 1
    return chunk_count

def sort_chunks_by_occurrence(chunks, chunk_count):
    for chunk in chunks:
        key = f"{chunk.get('source_file', '')}::{chunk['id']}"
        chunk["occurrence_count"] = chunk_count.get(key, 0)
    return sorted(chunks, key=lambda x: x["occurrence_count"], reverse=True)

def rerank_chunks_by_semantics(question, chunks, es_handler):
    if not chunks or not es_handler.embedding_type: return chunks
    try:
        question_vec = es_handler.encode_text(question)
        if question_vec is None: return chunks
        chunk_vecs = []
        valid_chunks = []
        for c in chunks:
            if 'embedding' in c and c['embedding']:
                chunk_vecs.append(c['embedding'])
                valid_chunks.append(c)
        if not valid_chunks: return chunks
        chunk_matrix = np.vstack(chunk_vecs)
        scores = cosine_similarity(question_vec, chunk_matrix)[0]
        for i, chunk in enumerate(valid_chunks):
            chunk['semantic_score'] = float(scores[i])
        reranked_chunks = sorted(valid_chunks, key=lambda x: x['semantic_score'], reverse=True)
        return reranked_chunks
    except Exception as e:
        print_log(f"语义重排失败: {e}")
        return chunks

def truncate_context(context, max_length=30000):
    if len(context) <= max_length: return context
    last_chunk_end = context.rfind('[Chunk ID:', 0, max_length)
    if last_chunk_end == -1: return context[:max_length] + "\n\n[已自动截断]"
    chunk_end = context.find('\n\n', last_chunk_end)
    if chunk_end == -1 or chunk_end > max_length: return context[:last_chunk_end] + "\n\n[已自动截断]"
    return context[:chunk_end] + "\n\n[已自动截断]"

def generate_conversation_summary(previous_summary, current_question, current_answer, max_summary_length=500):
    if not previous_summary:
        summary_prompt = f"请将以下问答对生成一个简洁的摘要：\n问题：{current_question}\n回答：{current_answer}\n请生成摘要："
    else:
        summary_prompt = f"请基于之前的对话摘要和当前问答，生成更新的对话摘要：\n摘要：{previous_summary}\n问：{current_question}\n答：{current_answer}\n请生成："
    system_prompt = f"你是一个对话摘要生成器。请生成一个简洁但信息完整的对话摘要，长度不超过{max_summary_length}字。"
    new_summary = call_llm(summary_prompt, system_prompt)
    return new_summary.strip()


# ══════════════════════════════════════════════════════════════════
# 维保领域 (Ops) - 基于图谱和语义重排的问答逻辑
# ══════════════════════════════════════════════════════════════════
def process_question_ops(question, neo4j_handler, es_handler, conversation_history="", stream=False):
    raw_matching_entities = neo4j_handler.find_entities_in_question(question)
    if not raw_matching_entities:
        system_prompt = f"你是一个专业的重型燃气轮机智能运维领域技术专家。\n请根据提供的<知识内容>，严谨、客观地回答用户的问题。\n\n以下是本次对话的历史摘要（仅供参考）：\n<{conversation_history}>"
        return {'answer': call_llm_stream(f"<用户问题>\n{question}", system_prompt), 'used_chunks': []}

    all_entity_names = [e['entity_name'] for e in raw_matching_entities]
    selected_entity_names = filter_entities_by_llm(question, all_entity_names)
    matching_entities = [e for e in raw_matching_entities if e['entity_name'] in selected_entity_names]
    
    related_relations = neo4j_handler.find_related_relations(selected_entity_names)
    extended_entities = neo4j_handler.find_extended_entities(selected_entity_names)
    all_entities = matching_entities + extended_entities

    all_locs = []
    for e in all_entities: all_locs.extend(e['chunk_locations'])
    valid_chunks = es_handler.retrieve_chunks_by_locations(all_locs)

    chunk_count = count_chunk_occurrences(all_entities)
    sorted_chunks = sort_chunks_by_occurrence(valid_chunks, chunk_count)
    sorted_chunks = sorted_chunks[:50] 
    reranked_chunks = rerank_chunks_by_semantics(question, sorted_chunks, es_handler)
    
    final_chunks = reranked_chunks[:10]

    context_list = []
    for i, c in enumerate(final_chunks, 1):
        context_list.append(f"【文本材料{i}】:\n{c['content']}")
    context = "\n\n".join(context_list)

    rel_list = []
    for r in related_relations:
        rel_list.append(f"- '{r['head_entity']}' 与 '{r['tail_entity']}' 有 '{r['relation']}' 关系。")
    rel_text = "\n".join(rel_list) if rel_list else "无相关关系信息。"

    truncated_context = truncate_context(context)
    system_prompt = f"""你是一个专业的重型燃气轮机智能运维领域技术专家。
请根据提供的<知识内容>，严谨、客观地回答用户的问题。
### 行为准则：
- 事实优先：仅基于提供的知识进行回答。
- 专业风格：使用工业维保领域的专业术语，逻辑清晰。
- 禁止格式：你的回答中【严禁】出现诸如 [1][2] 等引用角标。（真正的引用角标将由系统在后台自动计算注入）
历史摘要：\n<{conversation_history}>"""

    user_prompt = f"""<辅助信息（逻辑参考）>\n{rel_text}\n\n<知识内容（回答来源）>\n{truncated_context}\n\n<用户问题>\n{question}"""
    answer_gen = call_llm_stream(user_prompt, system_prompt)
    return {'answer': answer_gen, 'used_chunks': final_chunks}



# ══════════════════════════════════════════════════════════════════
# 检修领域 (Maint) - 基于全文混合检索与大修手册的问答逻辑
# ══════════════════════════════════════════════════════════════════
def process_question_maint(question, es_handler, conversation_history="", stream=False):
    # 1. 使用新增的混合检索引擎
    hits = es_handler.hybrid_search_maint(question, top_k=10)
    
    # 2. 格式化提取的 Hit，伪装成 ops 的 used_chunks 格式以适应 UI 和角标打点
    used_chunks = []
    context_parts = []
    
    for i, hit in enumerate(hits, start=1):
        src = hit["_source"]
        
        # 【修改点3】：使用正确的字段名提取真实的文本数据
        source_file = src.get("source_files", "未知检修手册")
        section_path = src.get("section_path", "综合")
        text_content = src.get("content", src.get("text", ""))
        
        # 组装结构化文本用于喂给 LLM
        formatted_text = f"--- 检修手册片段 {i} ---\n来源文档：{source_file}\n章节：{section_path}\n内容：\n{text_content}"
        context_parts.append(formatted_text)
        
        # 伪装 UI 需要的溯源字段格式
        used_chunks.append({
            "id": str(src.get("chunk_id", hit["_id"])),
            "global_id": src.get("global_id", hit["_id"]),
            "source_file": source_file,
            "section_path": section_path,
            "content": text_content,
            "embedding": src.get("embedding", []) # 传给下游做语义角标
        })

    context = "\n\n".join(context_parts)
    truncated_context = truncate_context(context)
    
    # 【修改点4】：调整大模型人设，因为数据源是手册而不是维修表单，改变 Prompt 的话术要求
    system_prompt = f"""你是一名专业的燃气轮机检修技术助手，专门解答设备大修、拆装、测量及故障处理相关问题。
你的回答依据来自真实的检修手册和规范指导。

回答规范：
1. 优先引用手册中的具体步骤、测量标准和技术要求，而非泛泛而谈。
2. 回答时注明关键背景（如具体的手册名称或章节），增强可信度。
3. 涉及拆装操作、力矩要求或间隙标准的内容，务必严谨，提醒用户以现场实际情况为准。
4. 禁止格式：你的回答中【严禁】出现诸如 [1][2] 等自动引用角标。（真正的引用角标将由系统在后台自动计算注入）。
5. 回答语言简洁专业，条理清晰。

历史摘要：\n<{conversation_history}>"""

    user_prompt = f"""以下是从检修手册中检索到的相关片段，请基于这些片段回答用户的问题。
========== 手册检索结果 ==========
{truncated_context}
=====================================
用户问题：{question}
请根据上述手册片段给出专业、准确的回答："""

    answer_gen = call_llm_stream(user_prompt, system_prompt)
    return {'answer': answer_gen, 'used_chunks': used_chunks}

# ══════════════════════════════════════════════════════════════════
# 主路由函数 (Router)
# ══════════════════════════════════════════════════════════════════
def process_question(question, neo4j_handler, es_handler, conversation_history="", stream=False):
    """
    动态路由网关：根据当前的配置域，自动将提问分发给不同底层逻辑的问答引擎。
    """
    active_domain = SETTINGS.get("ACTIVE_DOMAIN_NAME", "ops")
    print_log(f"当前激活域为 [{active_domain.upper()}]，使用专属处理管线。")
    
    if active_domain == "maint":
        return process_question_maint(question, es_handler, conversation_history, stream)
    else:
        return process_question_ops(question, neo4j_handler, es_handler, conversation_history, stream)