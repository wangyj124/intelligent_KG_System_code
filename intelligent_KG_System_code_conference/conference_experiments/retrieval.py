"""Independent text and graph retrieval with rank fusion."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field, fields
import json
import math
import re
from time import perf_counter
from typing import Any

from .clients import (
    ENTITY_MATCH, GRAPH_NEIGHBORS, GRAPH_RELATIONS, SOURCE_FIELDS, STOP_ENTITIES, Generation, ServiceError,
)

MODE_PATHS = {"llm-only": (), "text-rag": ("text",), "kg-rag": ("graph",), "hybrid": ("text", "graph")}
ASCII_WORD = r"[A-Za-z0-9_]"


def matches_entity(question: str, name: str) -> bool:
    name = name.strip()
    if len(name) < 2:
        return False
    left = rf"(?<!{ASCII_WORD})" if re.fullmatch(ASCII_WORD, name[0]) else ""
    right = rf"(?!{ASCII_WORD})" if re.fullmatch(ASCII_WORD, name[-1]) else ""
    return re.search(left + re.escape(name) + right, question, re.IGNORECASE | re.ASCII) is not None


@dataclass(frozen=True)
class Settings:
    bm25_top_k: int = 50
    knn_top_k: int = 50
    knn_num_candidates: int = 100
    graph_rerank_top_k: int = 50
    branch_top_k: int = 20
    final_top_k: int = 10
    rrf_constant: int = 60
    max_neighbors: int = 50
    max_graph_edges: int = 100
    entity_filter_threshold: int = 3
    max_selected_entities: int = 5
    triple_top_k: int = 20
    triple_max_chars: int = 5000
    context_max_chars: int = 100000
    location_batch_size: int = 128
    location_page_size: int = 256
    request_timeout: float = 90.0

    def __post_init__(self):
        for entry in fields(self):
            value = getattr(self, entry.name)
            if entry.name == "request_timeout":
                valid = type(value) in (int, float) and math.isfinite(value) and value > 0
            else:
                allow_zero = entry.name in ("entity_filter_threshold", "triple_top_k", "triple_max_chars")
                valid = type(value) is int and value >= (0 if allow_zero else 1)
            if not valid:
                raise ValueError(f"Invalid value for {entry.name}")
        if self.knn_top_k > self.knn_num_candidates or self.knn_num_candidates > 10000:
            raise ValueError("Require knn_top_k <= knn_num_candidates <= 10000")
        if self.final_top_k > self.branch_top_k:
            raise ValueError("Require final_top_k <= branch_top_k")
        if self.triple_max_chars >= self.context_max_chars:
            raise ValueError("Require triple_max_chars < context_max_chars")


@dataclass(frozen=True)
class Chunk:
    key: str
    global_id: str | None
    es_id: str | None
    chunk_id: str | None
    source_files: tuple[str, ...]
    section_path: str
    text: str
    embedding: Any = field(repr=False)

    @classmethod
    def from_hit(cls, hit):
        source = hit["_source"]
        source_files = source.get("source_files") or ()
        if isinstance(source_files, str):
            source_files = (source_files,)
        else:
            source_files = tuple(sorted(source_files))
        chunk_id = str(source["chunk_id"]) if source.get("chunk_id") is not None else None
        es_id = hit.get("_id")
        global_id = source.get("global_id")
        key = global_id or es_id
        if not key:
            if not source_files or chunk_id is None:
                raise ServiceError("es_chunk", "missing_identity")
            key = json.dumps([source_files, chunk_id], ensure_ascii=False, separators=(",", ":"))
        return cls(key, global_id, es_id, chunk_id, source_files, source.get("section_path") or "",
                   source.get("text") or source.get("content") or "", source.get("embedding"))

    def record(self):
        return {
            "key": self.key, "global_id": self.global_id, "es_id": self.es_id, "chunk_id": self.chunk_id,
            "source_files": self.source_files, "section_path": self.section_path, "text": self.text,
        }


@dataclass(frozen=True)
class Ranked:
    chunk: Chunk
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, float | int | None] = field(default_factory=dict)

    def record(self):
        return {"key": self.chunk.key, "ranks": self.ranks, "scores": self.scores}


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[Ranked]
    triples: list[dict]
    status: str
    reason: str | None = None


def fuse(channels: dict[str, list[Ranked]], constant: int, name: str, limit: int | None = None) -> list[Ranked]:
    by_key = {}
    scores = Counter()
    best_rank = {}
    for channel, hits in channels.items():
        seen = set()
        for position, hit in enumerate(hits, 1):
            key = hit.chunk.key
            if key in seen:
                continue
            seen.add(key)
            previous = by_key.get(key, hit)
            by_key[key] = Ranked(hit.chunk, {**previous.ranks, **hit.ranks, channel: position},
                                 {**previous.scores, **hit.scores})
            scores[key] += 1.0 / (constant + position)
            best_rank[key] = min(best_rank.get(key, position), position)
    keys = sorted(by_key, key=lambda key: (-scores[key], best_rank[key], key))[:limit]
    return [Ranked(by_key[key].chunk, {**by_key[key].ranks, name: rank},
                   {**by_key[key].scores, name: scores[key]}) for rank, key in enumerate(keys, 1)]


def parse_locations(value):
    if not value:
        return set(), False
    try:
        mapping = json.loads(value)
    except (TypeError, ValueError):
        return set(), True
    if not isinstance(mapping, dict):
        return set(), True
    result = set()
    invalid = False
    for source_file, identifiers in mapping.items():
        if not source_file or not isinstance(identifiers, list):
            invalid = True
            continue
        for chunk_id in identifiers:
            if type(chunk_id) not in (str, int) or str(chunk_id) == "":
                invalid = True
            else:
                result.add((source_file, str(chunk_id)))
    return result, invalid


def relation_record(row):
    main = (row.get("main_type") or "").strip()
    subtype = (row.get("sub_type") or "").strip()
    semantic = (row.get("full_type") or "").strip() or (f"{main}({subtype})" if main and subtype else main or subtype)
    locations, invalid = parse_locations(row.get("locations"))
    return {
        "id": row["id"], "head": row["head"], "relation": semantic or None, "tail": row["tail"],
        "edge_type": row["edge_type"], "full_type": row.get("full_type"), "main_type": main, "sub_type": subtype,
        "locations": sorted(locations), "invalid_locations": invalid,
    }


def unique_triples(relations):
    triples = {}
    for edge in relations:
        head, relation, tail = (edge[key] for key in ("head", "relation", "tail"))
        if head and relation and tail:
            triples.setdefault((head, relation, tail), []).append(edge["id"])
    return [{"head": key[0], "relation": key[1], "tail": key[2], "edge_ids": ids} for key, ids in triples.items()]


class QuestionRetrieval:
    def __init__(self, clients, settings: Settings, generation: Generation, question: str, trace: dict):
        self.clients = clients
        self.settings = settings
        self.generation = generation
        self.question = question
        self.trace = trace
        self._vector = None
        self._embedding_error = None
        self._embedding_s = 0.0
        self._results = {}
        self._chunk_keys = defaultdict(dict)

    def query_vector(self, path):
        trace = self.trace[path]
        trace["embedding_used"] = True
        if self._vector is None and self._embedding_error is None:
            start = perf_counter()
            try:
                self._vector = self.clients.embedding(self.question)
            except ServiceError as error:
                self._embedding_error = error
            finally:
                self._embedding_s = perf_counter() - start
                trace["embedding_executed_s"] = self._embedding_s
        if self._embedding_error:
            raise self._embedding_error
        return self._vector

    def remember(self, chunk, path):
        self.trace["chunks"].setdefault(chunk.key, chunk.record())
        self._chunk_keys[path][chunk.key] = None

    def _text_hits(self, hits, name):
        ranked = []
        seen = set()
        for rank, hit in enumerate(hits, 1):
            chunk = Chunk.from_hit(hit)
            self.remember(chunk, "text")
            if chunk.key not in seen and chunk.text.strip():
                seen.add(chunk.key)
                ranked.append(Ranked(chunk, {name: rank}, {name: hit.get("_score")}))
        return ranked

    def text(self):
        start = perf_counter()
        trace = self.trace["text"] = {}
        try:
            query = {
                "multi_match": {"query": self.question, "fields": ["content^2", "text^2", "section_path"],
                                "type": "best_fields"},
            }
            bm25 = self._text_hits(self.clients.search(
                "bm25", query=query, size=self.settings.bm25_top_k, source_includes=SOURCE_FIELDS,
            ), "bm25")
            trace["bm25"] = [hit.record() for hit in bm25]
            knn_query = {"field": "embedding", "query_vector": self.query_vector("text"),
                         "k": self.settings.knn_top_k, "num_candidates": self.settings.knn_num_candidates}
            knn = self._text_hits(self.clients.search(
                "knn", knn=knn_query, size=self.settings.knn_top_k, source_includes=SOURCE_FIELDS,
            ), "knn")
            trace["knn"] = [hit.record() for hit in knn]
            merged = fuse({"bm25": bm25, "knn": knn}, self.settings.rrf_constant, "text_rag", self.settings.branch_top_k)
            trace["ranked"] = [hit.record() for hit in merged]
            status = "ok" if merged else "empty"
            return RetrievalResult(merged, [], status, None if merged else "no_text_hits")
        finally:
            trace["elapsed_s"] = round(perf_counter() - start, 6)

    def _select_entities(self, names, trace):
        if len(names) <= self.settings.entity_filter_threshold:
            trace["entity_filter"] = "below_threshold"
            return names
        limit = self.settings.max_selected_entities
        minimum = min(3, limit)
        system = (
            f"你是知识图谱实体筛选助手。挑选与问题最相关的 {minimum} 至 {limit} 个候选实体，"
            "优先选择区分度高的专有名词。仅输出由候选实体名称组成的 JSON 字符串数组。"
        )
        user = "问题：" + self.question + "\n候选实体：" + json.dumps(names, ensure_ascii=False)
        answer = self.clients.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            self.generation, "entity_filter",
        ).text
        match = re.search(r"\[.*?\]", answer, re.DOTALL)
        try:
            items = json.loads(match.group()) if match else []
        except ValueError:
            items = []
        selected = list(dict.fromkeys(item for item in items if isinstance(item, str) and item in names))
        if selected:
            trace["entity_filter"] = "selected"
            return selected[:limit]
        trace["entity_filter"] = "invalid_output_fallback"
        return names[:limit]

    def _retrieve_locations(self, locations):
        matches = {}
        pairs = sorted(locations)
        for offset in range(0, len(pairs), self.settings.location_batch_size):
            document_ids = defaultdict(list)
            for name, chunk_id in pairs[offset:offset + self.settings.location_batch_size]:
                document_ids[name].append(chunk_id)
            clauses = [{"bool": {"filter": [{"term": {"source_files": name}}, {"terms": {"chunk_id": ids}}]}}
                       for name, ids in document_ids.items()]
            query = {"bool": {"should": clauses, "minimum_should_match": 1}}
            paging = {}
            while True:
                hits = self.clients.search(
                    "es_locations", query=query, size=self.settings.location_page_size,
                    sort=["_shard_doc"], source_includes=[*SOURCE_FIELDS, "embedding"], **paging,
                )
                for hit in hits:
                    chunk = Chunk.from_hit(hit)
                    self.remember(chunk, "graph")
                    matches[chunk.key] = chunk
                if len(hits) < self.settings.location_page_size:
                    break
                paging = {"search_after": hits[-1]["sort"]}
        return list(matches.values())

    def _graph_chunks(self, entities, trace):
        locations = Counter()
        invalid = []
        for entity in entities:
            positions, malformed = parse_locations(entity["locations"])
            locations.update(positions)
            if malformed:
                invalid.append(entity["id"])
        trace["invalid_entity_location_ids"] = invalid
        trace["requested_locations"] = sorted(locations)
        chunks = self._retrieve_locations(locations)
        matched = set()
        blank = set()
        usable = []
        for chunk in chunks:
            matches = {(name, chunk.chunk_id) for name in chunk.source_files} & locations.keys()
            if chunk.text.strip():
                matched.update(matches)
                usable.append((chunk, sum(locations[pair] for pair in matches)))
            else:
                blank.update(matches)
        missing = locations.keys() - matched
        trace["unresolved_locations"] = sorted(missing)
        trace["blank_text_locations"] = sorted(blank - matched)
        trace["located_chunks"] = [
            {"key": chunk.key, "occurrence_count": frequency}
            for chunk, frequency in sorted(usable, key=lambda pair: (-pair[1], pair[0].key))
        ]
        if not usable:
            return [], "location_failure", "no_usable_source_chunks"
        candidates = sorted(usable, key=lambda pair: (-pair[1], pair[0].key))[:self.settings.graph_rerank_top_k]
        vector = self.query_vector("graph")
        query_norm = math.sqrt(math.fsum(x * x for x in vector))
        ranked = []
        for rank, (chunk, frequency) in enumerate(candidates, 1):
            embed = chunk.embedding
            score = None
            if embed and len(embed) == len(vector):
                norm = math.sqrt(math.fsum(x * x for x in embed))
                if norm and math.isfinite(norm):
                    score = math.fsum(x * y for x, y in zip(vector, embed)) / (query_norm * norm)
            ranked.append(Ranked(chunk, {"occurrence": rank}, {"occurrence": frequency, "cosine": score}))
        ranked.sort(key=lambda hit: (hit.scores["cosine"] is None, -(hit.scores["cosine"] or 0),
                                     hit.ranks["occurrence"]))
        trace["semantic_rerank"] = [hit.record() for hit in ranked]
        trace["unscored_chunk_keys"] = [hit.chunk.key for hit in ranked if hit.scores["cosine"] is None]
        if len(trace["unscored_chunk_keys"]) == len(ranked):
            raise ServiceError("graph_rerank", "no_valid_candidate_embeddings")
        ranked = [Ranked(hit.chunk, {**hit.ranks, "kg_rag": rank}, hit.scores)
                  for rank, hit in enumerate(ranked[:self.settings.branch_top_k], 1)]
        partial = bool(missing or invalid)
        return ranked, "location_partial" if partial else "ok", "some_locations_unusable" if partial else None

    def graph(self):
        start = perf_counter()
        trace = self.trace["graph"] = {}
        try:
            candidates = self.clients.graph_query("entity_match", ENTITY_MATCH, question=self.question, stop=list(STOP_ENTITIES))
            raw = [entity for entity in candidates if matches_entity(self.question, entity["name"])]
            raw_ids = {entity["id"] for entity in raw}
            trace["boundary_rejected_entities"] = [
                {"id": entity["id"], "name": entity["name"]} for entity in candidates if entity["id"] not in raw_ids
            ]
            trace["matched_entities"] = raw
            names = list(dict.fromkeys(entity["name"] for entity in raw))
            if not names:
                return RetrievalResult([], [], "empty", "no_matching_entities")
            selected = self._select_entities(names, trace)
            seeds = [entity for entity in raw if entity["name"] in selected]
            trace["selected_entity_names"] = selected
            trace["selected_entities"] = seeds
            ids = [entity["id"] for entity in seeds]
            rows = self.clients.graph_query("relations", GRAPH_RELATIONS, ids=ids, limit=self.settings.max_graph_edges)
            relations = [relation_record(row) for row in rows]
            trace["relations"] = relations
            triples = unique_triples(relations)
            trace["triple_candidates"] = triples
            neighbors = self.clients.graph_query("neighbors", GRAPH_NEIGHBORS, ids=ids, limit=self.settings.max_neighbors)
            trace["neighbors"] = neighbors
            chunks, status, reason = self._graph_chunks(seeds + neighbors, trace)
            trace["ranked"] = [hit.record() for hit in chunks]
            return RetrievalResult(chunks, triples, status, reason)
        finally:
            trace["elapsed_s"] = round(perf_counter() - start, 6)

    def run(self, mode):
        if mode == "llm-only":
            return RetrievalResult([], [], "not_applicable")
        if mode == "text-rag":
            return self._path("text")
        if mode == "kg-rag":
            return self._path("graph")
        if mode == "hybrid":
            text = self._path("text")
            graph = self._path("graph")
            start = perf_counter()
            merged = fuse({"text_rag": text.chunks, "kg_rag": graph.chunks},
                          self.settings.rrf_constant, "hybrid")
            self.trace["hybrid"] = [hit.record() for hit in merged]
            self.trace["fusion_s"] = perf_counter() - start
            if graph.status in ("location_failure", "location_partial"):
                status, reason = graph.status, graph.reason
            else:
                status, reason = ("ok", None) if merged else ("empty", "both_paths_empty")
            return RetrievalResult(merged, graph.triples, status, reason)
        raise ValueError(f"Unknown mode: {mode}")

    def _path(self, path):
        if path not in self._results:
            try:
                result = self.text() if path == "text" else self.graph()
            except ServiceError as error:
                self.trace[path].update(status="service_error", reason=error.code)
                result = error
            else:
                self.trace[path].update(status=result.status, reason=result.reason)
            self._results[path] = result
        result = self._results[path]
        if isinstance(result, ServiceError):
            raise result
        return result

    def completed_paths(self):
        return set(self._results)

    def record_for(self, mode):
        paths = MODE_PATHS[mode]
        catalog = {key: self.trace["chunks"][key] for path in paths for key in self._chunk_keys[path]}
        record = {"chunks": catalog, **{path: self.trace[path] for path in paths if path in self.trace}}
        if mode == "hybrid" and "hybrid" in self.trace:
            record["hybrid"] = self.trace["hybrid"]
        return record

    def retrieval_cost(self, mode, previously_completed):
        paths = {name: self.trace[name] for name in MODE_PATHS[mode] if name in self.trace}
        path_s = {name: max(0.0, trace["elapsed_s"] - trace.get("embedding_executed_s", 0.0))
                  for name, trace in paths.items()}
        embedding_s = self._embedding_s if any(trace.get("embedding_used") for trace in paths.values()) else 0.0
        fusion_s = self.trace.get("fusion_s", 0.0) if mode == "hybrid" else 0.0
        return {
            "path_without_embedding_s": {name: round(seconds, 6) for name, seconds in path_s.items()},
            "embedding_s": round(embedding_s, 6),
            "fusion_s": round(fusion_s, 6),
            "attributed_s": round(sum(path_s.values()) + embedding_s + fusion_s, 6),
            "reused_paths": [name for name in paths if name in previously_completed],
        }

