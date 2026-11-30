"""Read-only MAINT data access and the existing QA gateway protocol."""

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

SOURCE_ROOT = Path("/home/sjtu26/intelligent_KG_System_code")
GRAPH_LOG_DIR = Path("/home/sjtu26/neo4j_kg/data/transactions/neo4j")
GRAPH_URI = "bolt://127.0.0.1:7688"
GRAPH_DATABASE = "neo4j"
ES_URL = "http://127.0.0.1:9201"
ES_INDEX = "chunks_knowledge"
ES_KEEP_ALIVE = "20m"
EMBEDDING_DIMS = 1024
SOURCE_FIELDS = ["global_id", "chunk_id", "source_files", "section_path", "text", "content"]

STOP_ENTITIES = (
    "燃气轮机", "燃机", "系统", "设备", "部件", "大修", "检修", "拆卸", "检查", "测量", "手册", "作业",
)

ENTITY_MATCH = """
MATCH (e:实体)
WHERE size(trim(e.name)) >= 2 AND toLower($question) CONTAINS toLower(trim(e.name))
      AND NOT e.name IN $stop
RETURN elementId(e) AS id, e.name AS name, e.entity_type AS entity_type, e.locations AS locations
ORDER BY size(name) DESC, name, id
"""

GRAPH_RELATIONS = """
UNWIND $ids AS seed_id
MATCH (seed:实体)-[r:RELATION]-(:实体)
WHERE elementId(seed) = seed_id
WITH DISTINCT r
WITH r, startNode(r) AS h, endNode(r) AS t
RETURN elementId(r) AS id, h.name AS head, t.name AS tail,
       type(r) AS edge_type, r.fullType AS full_type, r.type AS main_type,
       r.subType AS sub_type, r.locations AS locations,
       CASE WHEN elementId(h) IN $ids AND elementId(t) IN $ids THEN 1 ELSE 0 END AS both_seeds
ORDER BY both_seeds DESC, head, tail, full_type, main_type, sub_type, id
LIMIT $limit
"""

GRAPH_NEIGHBORS = """
UNWIND $ids AS seed_id
MATCH (seed:实体)-[:RELATION]-(n:实体)
WHERE elementId(seed) = seed_id AND NOT elementId(n) IN $ids
WITH DISTINCT n
RETURN elementId(n) AS id, n.name AS name, n.entity_type AS entity_type, n.locations AS locations
ORDER BY name, id
LIMIT $limit
"""


class ServiceError(RuntimeError):
    """Structured service failure whose details are safe to put in JSONL."""

    def __init__(self, stage: str, code: str):
        self.stage = stage
        self.code = code
        super().__init__(f"{stage}: {code}")


def service_error(stage: str, error: Exception) -> ServiceError:
    response = getattr(error, "response", None)
    status = getattr(error, "status_code", None) or getattr(response, "status_code", None)
    code = str(status) if isinstance(status, int) else type(error).__name__
    return ServiceError(stage, code)


def read_config(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8-sig") as handle:
            return json.load(handle)
    except (OSError, ValueError) as error:
        raise service_error("configuration", error) from None


@dataclass(frozen=True)
class Generation:
    model: str
    temperature: float
    max_tokens: int


@dataclass(frozen=True)
class ChatResult:
    text: str
    finish_reason: str | None
    usage: dict[str, int] | None = None


class LiveClients:
    def __init__(self, source_root: Path, graph_log_dir: Path, timeout: float):
        self.source_root = source_root
        self.graph_log_dir = graph_log_dir
        self.timeout = timeout
        self._stack = ExitStack()
        self._http = None
        self._es = None
        self._graph = None
        self._pit_id = None
        self._maint = None
        self._chat = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)

    def _maint_config(self):
        if self._maint is None:
            self._maint = read_config(self.source_root / "maint" / "maint_config.json")
        return self._maint

    def _chat_config(self):
        if self._chat is None:
            llm = read_config(self.source_root / "qa" / "qa_config.json")["llm"]
            if llm.get("qa_type") != "openai_api":
                raise ServiceError("configuration", "unsupported_qa_backend")
            self._chat = llm["openai_api"]
        return self._chat

    def generation_defaults(self) -> Generation:
        cfg = self._chat_config()
        return Generation(cfg["model_name"], 0.0, 4096)

    def _post(self, endpoint, cfg, payload, stage, *, stream=False):
        import requests

        if self._http is None:
            self._http = self._stack.enter_context(requests.Session())
        try:
            resp = self._http.post(
                cfg["base_url"].rstrip("/") + endpoint,
                headers={"Authorization": "Bearer " + cfg["api_key"]},
                json=payload, timeout=self.timeout, stream=stream,
            )
            try:
                resp.raise_for_status()
            except requests.RequestException:
                resp.close()
                raise
            return resp
        except requests.RequestException as error:
            raise service_error(stage, error) from None

    def chat(self, messages, generation: Generation, stage: str) -> ChatResult:
        import requests

        payload = {
            "model": generation.model,
            "messages": messages,
            "temperature": generation.temperature,
            "max_tokens": generation.max_tokens,
            "stream": True,
        }
        pieces = []
        completed = False
        finish_reason = None
        usage = None
        try:
            with self._post("/chat/completions", self._chat_config(), payload, stage, stream=True) as resp:
                for line in resp.iter_lines():
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        completed = True
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise ServiceError(stage, "gateway_error")
                    if isinstance(event.get("usage"), dict):
                        usage = {key: event["usage"][key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                                 if type(event["usage"].get(key)) is int}
                    for choice in event.get("choices", ()):
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            pieces.append(delta["content"])
                        if isinstance(choice.get("finish_reason"), str):
                            finish_reason = choice["finish_reason"]
                            completed = True
        except (requests.RequestException, ValueError, TypeError, AttributeError) as error:
            raise service_error(stage, error) from None
        if not completed:
            raise ServiceError(stage, "incomplete_stream")
        answer = "".join(pieces).strip()
        if not answer:
            raise ServiceError(stage, "empty_response")
        return ChatResult(answer, finish_reason, usage)

    def embedding(self, question: str) -> list[float]:
        cfg = self._maint_config()["embedding"]["remote_api"]
        payload = {"model": cfg["model_name"], "input": question}
        try:
            with self._post("/embeddings", cfg, payload, "embedding") as resp:
                vector = resp.json()["data"][0]["embedding"]
            if (
                len(vector) != EMBEDDING_DIMS
                or not all(isinstance(x, (float, int)) and math.isfinite(x) for x in vector)
                or not any(vector)
            ):
                raise ServiceError("embedding", "invalid_vector")
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise service_error("embedding", error) from None
        return vector

    def _get_es(self):
        from elasticsearch import Elasticsearch

        if self._es is None:
            cfg = self._maint_config()["elasticsearch"]
            self._es = self._stack.enter_context(Elasticsearch(
                ES_URL, basic_auth=(cfg["user"], cfg["password"]),
                request_timeout=self.timeout, max_retries=0,
            ))
        return self._es

    def open_text_snapshot(self) -> str:
        if self._pit_id is None:
            try:
                response = self._get_es().open_point_in_time(index=ES_INDEX, keep_alive=ES_KEEP_ALIVE)
                self._pit_id = response["id"]
            except Exception as error:
                raise service_error("es_open_snapshot", error) from None
            self._stack.callback(self._close_text_snapshot)
        return hashlib.sha256(self._pit_id.encode()).hexdigest()

    def _close_text_snapshot(self):
        try:
            self._es.close_point_in_time(id=self._pit_id)
        except Exception as error:
            raise service_error("es_close_snapshot", error) from None
        finally:
            self._pit_id = None

    def search(self, stage: str, **query):
        if self._pit_id is None:
            raise ServiceError(stage, "snapshot_not_open")
        try:
            response = self._es.search(
                pit={"id": self._pit_id, "keep_alive": ES_KEEP_ALIVE},
                allow_partial_search_results=False,
                **query,
            )
            self._pit_id = response.get("pit_id", self._pit_id)
            if response["timed_out"] or response["_shards"]["failed"]:
                raise ServiceError(stage, "incomplete_search")
            return response["hits"]["hits"]
        except ServiceError:
            raise
        except Exception as error:
            raise service_error(stage, error) from None

    def _get_graph(self):
        from neo4j import GraphDatabase

        if self._graph is None:
            cfg = self._maint_config()["neo4j"]
            self._graph = self._stack.enter_context(GraphDatabase.driver(
                GRAPH_URI, auth=(cfg["user"], cfg["password"]), connection_timeout=self.timeout,
            ))
        return self._graph

    def graph_query(self, stage: str, query: str, **params):
        from neo4j import READ_ACCESS, Query

        try:
            with self._get_graph().session(database=GRAPH_DATABASE, default_access_mode=READ_ACCESS) as session:
                return session.run(Query(query, timeout=self.timeout), **params).data()
        except Exception as error:
            raise service_error(stage, error) from None

    def graph_version(self):
        database_id = self.graph_query("graph_version", "CALL db.info() YIELD id RETURN id")[0]["id"]
        try:
            logs = sorted(self.graph_log_dir.glob("neostore.transaction.db.*"))
            version = []
            for path in logs:
                if path.name.rsplit(".", 1)[1].isdigit():
                    stat = path.stat()
                    version.append((path.name, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except OSError as error:
            raise service_error("graph_version", error) from None
        if not version:
            raise ServiceError("graph_version", "transaction_log_unavailable")
        return {"database_id": database_id, "transaction_log_sha256": hashlib.sha256(
            json.dumps(version, separators=(",", ":")).encode()
        ).hexdigest()}

