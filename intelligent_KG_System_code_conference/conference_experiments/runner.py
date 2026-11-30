"""Shared prompt, evidence budget and experiment records."""

from dataclasses import asdict
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from .clients import ES_INDEX, GRAPH_DATABASE, Generation, ServiceError
from .retrieval import QuestionRetrieval, Settings

MODES = ("llm-only", "text-rag", "kg-rag", "hybrid")
GRAPH_MODES = ("kg-rag", "hybrid")
PROMPT_VERSION = "maint-conference-v1"
SYSTEM_PROMPT = """你是一名燃气轮机检修技术助手。请用中文专业、清晰地回答问题。
有检索原文时，以原文为主要依据，准确保留技术条件、单位和数值，并尽可能说明文档或章节。
关系三元组是结构化辅助信息。遇到冲突以原文为准。原文不足时说明证据缺口，避免编造手册、章节或技术参数。
未提供检索原文时，可以依据自身知识回答，并说明需要原始资料或现场核实的不确定信息。"""
TRIPLE_HEADER = "【图谱三元组（辅助）】\n"
TEXT_HEADER = "【检索原文（主要依据）】\n"
TRUNCATION_MARK = "…[截断]"


def pack_context(chunks, triples, cfg: Settings):
    triple_lines = []
    input_triples = []
    triple_chars = len(TRIPLE_HEADER)
    for triple in triples[:cfg.triple_top_k]:
        line = f"({triple['head']} | {triple['relation']} | {triple['tail']})\n"
        if triple_chars + len(line) > cfg.triple_max_chars:
            break
        triple_lines.append(line)
        input_triples.append(triple)
        triple_chars += len(line)
    context = TRIPLE_HEADER + "".join(triple_lines) if triple_lines else ""
    input_chunks = []
    for rank, ranked in enumerate(chunks[:cfg.final_top_k], 1):
        chunk = ranked.chunk
        header = f"【片段 {rank}】"
        if chunk.source_files:
            header += " 来源：" + "、".join(chunk.source_files)
        if chunk.section_path:
            header += " 章节：" + chunk.section_path
        prefix = ("\n" if context else "") + (TEXT_HEADER if not input_chunks else "") + header + "\n"
        remaining = cfg.context_max_chars - len(context) - len(prefix)
        if remaining <= len(TRUNCATION_MARK) and len(chunk.text) > remaining:
            break
        shortened = len(chunk.text) > remaining
        text = chunk.text[:remaining - len(TRUNCATION_MARK)] if shortened else chunk.text
        context += prefix + text + (TRUNCATION_MARK if shortened else "")
        input_chunks.append({"key": chunk.key, "rank": rank, "text": text, "truncated": shortened})
        if shortened:
            break
    chunks_expected = min(cfg.final_top_k, len(chunks))
    return {
        "text": context,
        "length_chars": len(context),
        "max_chars": cfg.context_max_chars,
        "triple_length_chars": triple_chars if triple_lines else 0,
        "chunk_count": len(input_chunks),
        "triple_count": len(input_triples),
        "triples": input_triples,
        "chunks": input_chunks,
        "truncation": {
            "triples_omitted_by_top_k": max(0, len(triples) - cfg.triple_top_k),
            "triples_omitted_by_budget": min(len(triples), cfg.triple_top_k) - len(input_triples),
            "chunks_omitted_by_top_k": max(0, len(chunks) - cfg.final_top_k),
            "chunks_omitted_by_budget": chunks_expected - len(input_chunks),
            "shortened_chunk_key": next((item["key"] for item in input_chunks if item["truncated"]), None),
        },
    }


def prompt_messages(question, context):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"问题：{question}\n\n【证据】\n{context}"},
    ]


def error_record(error):
    return {"stage": error.stage, "code": error.code}


class ExperimentRunner:
    def __init__(self, clients, settings: Settings, generation: Generation):
        self.clients = clients
        self.settings = settings
        self.generation = generation

    def run_question(self, question: str, mode: str, *, question_id=None, run_id=None, snapshot_errors=None, search=None, prepare_only=False):
        start = perf_counter()
        record = {
            "schema_version": 2,
            "run_id": run_id,
            "question_id": question_id,
            "question": question,
            "mode": mode,
            "domain": "maint",
            "history": False,
            "prompt_version": PROMPT_VERSION,
            "status": "ok",
            "retrieval_status": None,
            "retrieval_reason": None,
            "retrieval": {"chunks": {}},
            "context": None,
            "messages": None,
            "input": None,
            "answer": None,
            "generation_finish_reason": None,
            "generation_truncated": None,
            "generation_usage": None,
            "error": None,
            "elapsed_s": {"retrieval": None, "retrieval_wall": None, "context": None,
                          "generation": None, "total": None, "actual_total": None},
        }
        snapshot_errors = snapshot_errors or {}
        phase = "retrieval"
        phase_start = start
        search = search or QuestionRetrieval(self.clients, self.settings, self.generation, question, {"chunks": {}})
        completed = search.completed_paths()
        try:
            if mode != "llm-only" and "es" in snapshot_errors:
                raise snapshot_errors["es"]
            if mode in GRAPH_MODES and "graph" in snapshot_errors:
                raise snapshot_errors["graph"]
            retrieved = search.run(mode)
            record["retrieval_status"] = retrieved.status
            record["retrieval_reason"] = retrieved.reason
            record["retrieval"]["final_ranked"] = [hit.record() for hit in retrieved.chunks[:self.settings.final_top_k]]
            record["elapsed_s"]["retrieval_wall"] = round(perf_counter() - phase_start, 6)
            phase = "context"
            phase_start = perf_counter()
            context = pack_context(retrieved.chunks, retrieved.triples, self.settings)
            messages = prompt_messages(question, context["text"])
            record["context"] = context
            record["messages"] = messages
            record["input"] = {
                "messages_chars": sum(len(item["content"]) for item in messages),
                "evidence_chars": context["length_chars"], "text_chunks": context["chunk_count"],
                "triples": context["triple_count"],
            }
            record["elapsed_s"]["context"] = round(perf_counter() - phase_start, 6)
            if prepare_only:
                record["status"] = "prepared"
            else:
                phase = "generation"
                phase_start = perf_counter()
                generated = self.clients.chat(messages, self.generation, "generation")
                record["answer"] = generated.text
                record["generation_finish_reason"] = generated.finish_reason
                if generated.finish_reason is not None:
                    record["generation_truncated"] = generated.finish_reason == "length"
                record["generation_usage"] = generated.usage
        except ServiceError as error:
            record["status"] = "service_error"
            record["error"] = error_record(error)
            if phase == "retrieval":
                record["retrieval_status"] = "service_error"
        finally:
            elapsed = record["elapsed_s"]
            elapsed["retrieval_wall" if phase == "retrieval" else phase] = round(perf_counter() - phase_start, 6)
            costs = search.retrieval_cost(mode, completed)
            record["retrieval_cost"] = costs
            elapsed["retrieval"] = costs["attributed_s"]
            record["retrieval"].update(search.record_for(mode))
            elapsed["actual_total"] = round(perf_counter() - start, 6)
            elapsed["total"] = round(max(0, elapsed["actual_total"] - elapsed["retrieval_wall"]) + elapsed["retrieval"], 6)
        return record

    def run_batch(self, questions, modes, save_record):
        run_id = str(uuid4())
        manifest = {
            "schema_version": 2,
            "run_id": run_id,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "domain": "maint",
            "prompt_version": PROMPT_VERSION,
            "settings": asdict(self.settings),
            "generation": asdict(self.generation),
            "modes": list(modes),
            "snapshot": {"es": None, "neo4j": None},
            "records": 0,
            "service_errors": 0,
        }
        errors = {}
        graph_before = None
        if any(mode in GRAPH_MODES for mode in modes):
            try:
                graph_before = self.clients.graph_version()
                manifest["snapshot"]["neo4j"] = {"database": GRAPH_DATABASE, "before": graph_before}
            except ServiceError as error:
                errors["graph"] = error
                manifest["snapshot"]["neo4j"] = {"status": "unavailable", "error": error_record(error)}
        if any(mode != "llm-only" for mode in modes):
            try:
                pit = self.clients.open_text_snapshot()
                manifest["snapshot"]["es"] = {"index": ES_INDEX, "point_in_time_sha256": pit, "status": "opened"}
            except ServiceError as error:
                errors["es"] = error
                manifest["snapshot"]["es"] = {"index": ES_INDEX, "status": "unavailable", "error": error_record(error)}
        for question_id, question in questions:
            shared = (QuestionRetrieval(self.clients, self.settings, self.generation, question, {"chunks": {}})
                      if len(modes) > 1 else None)
            for mode in modes:
                record = self.run_question(question, mode, question_id=question_id, run_id=run_id,
                                           snapshot_errors=errors, search=shared)
                save_record(record)
                manifest["records"] += 1
                manifest["service_errors"] += record["status"] == "service_error"
        if graph_before is not None:
            graph = manifest["snapshot"]["neo4j"]
            try:
                graph["after"] = self.clients.graph_version()
                graph["status"] = "verified_unchanged" if graph["after"] == graph_before else "changed"
            except ServiceError as error:
                graph.update(status="unverified", error=error_record(error))
        graph = manifest["snapshot"]["neo4j"]
        manifest["valid"] = not errors and (graph is None or graph["status"] == "verified_unchanged")
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        return manifest

