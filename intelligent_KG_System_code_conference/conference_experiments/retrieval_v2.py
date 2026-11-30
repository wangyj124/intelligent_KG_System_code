"""Opt-in conference retrieval with normalized entity links and source-aware ranking."""

from collections import Counter, defaultdict
from dataclasses import dataclass, fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
from time import perf_counter
import unicodedata
from uuid import uuid4

from .clients import EMBEDDING_DIMS, LiveClients, STOP_ENTITIES, ServiceError, service_error
from .retrieval import (
    Chunk, QuestionRetrieval, Ranked, RetrievalResult, Settings, fuse, matches_entity,
    parse_locations, relation_record, unique_triples,
)
from .runner import SYSTEM_PROMPT, pack_context, prompt_messages

RETRIEVAL_VERSION = "v2.1"
PROMPT_VERSION_V2 = "maint-conference-v2"
SYSTEM_PROMPT_V2 = (
    SYSTEM_PROMPT + "\n标准规程以标记为[大修手册]的原文为准。现场异常与处置经验结合"
    "标记为[现场PR案例]的证据补充，明确区分标准要求、个案建议和实际实施反馈。"
)
ENTITY_CATALOG = """
MATCH (n:实体)
WHERE n.name IS NOT NULL
RETURN elementId(n) AS id, n.name AS name, n.entity_type AS entity_type,
       n.locations AS locations, COUNT { (n)-[:RELATION]-() } AS degree
ORDER BY name, id
"""
INCIDENT_EDGES = """
UNWIND $ids AS id
MATCH (seed:实体)-[r:RELATION]-(other:实体)
WHERE elementId(seed) = id
WITH DISTINCT r
WITH r, startNode(r) AS h, endNode(r) AS t
RETURN elementId(r) AS id, elementId(h) AS head_id, elementId(t) AS tail_id,
       h.name AS head, t.name AS tail, type(r) AS edge_type,
       r.fullType AS full_type, r.type AS main_type, r.subType AS sub_type,
       r.locations AS locations, r.source_files AS source_files
"""
NORMAL_NUMBERS = str.maketrans("一二三四", "1234")
NUMERIC_TOKEN = re.compile(r"(?<=第)[一二三四](?=级|号|段)|[一二三四](?=级|号|段|#)|(?<=#)[一二三四]")
ABBREVIATION = re.compile(r"(?<![a-z0-9_])(tv|tb|cb|cv|igv)\s*([0-9]{1,2})?(?![a-z0-9_])")
BLADE_GROUPS = {"tv": ("透平", "静叶"), "tb": ("透平", "动叶"),
                "cb": ("压气机", "动叶"), "cv": ("压气机", "静叶")}
PR_NAME = re.compile(r"sgc[.]sd[.]se", re.I)
RUN_SUFFIX = re.compile(r"(?:_{1,2}(?:er|retry|reupload)_\d+_\d+)+$", re.I)
PR_NUMBER = re.compile(r"SGC\.SD\.SE-\d{4,6}-PR-\d{3}(?!\d)", re.I)
UPLOAD_PREFIX = re.compile(r"^(?:[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|[a-f0-9]{32})[_-]", re.I)


@dataclass(frozen=True)
class SettingsV2(Settings):
    normalize_entities: bool = True
    entity_vector_enabled: bool = True
    entity_exact_min: int = 2
    entity_vector_top_k: int = 10
    entity_batch_size: int = 64
    graph_expansion_hops: int = 2
    exclude_node_types: tuple = ("检修人员",)
    exclude_entity_names: tuple = (
        "等效运行小时数", "启动次数", "运行小时数", "动态小时数", "快速启次数",
        "等效燃烧小时数", "等效循环次数", "EOH", "OH", "DYN OH", "EFH", "EC",
    )
    exclude_execution_subtypes: tuple = ("编制", "审核")
    second_hop_max_frontier_degree: int = 80
    second_hop_neighbors_per_frontier: int = 6
    second_hop_edge_limit: int = 60
    priority_relations: tuple = ("发生", "引起", "表现为", "用于诊断", "采取", "先于")
    graph_rerank_top_k: int = 250
    edge_location_weight: float = 3.0
    seed_location_weight: float = 1.0
    neighbor_location_weight: float = 0.35
    w_text: float = 0.65
    w_kg: float = 0.35
    hybrid_rrf_constant: int = 20
    hybrid_text_floor: int = 6
    hybrid_pr_per_document: int = 2
    hybrid_include_triples: bool = True
    resolve_provenance_aliases: bool = False
    adaptive_triple_gating: bool = False
    short_query_max_chars: int = 40
    final_top_k: int = 15
    source_labels: bool = True

    def __post_init__(self):
        Settings(**{f.name: getattr(self, f.name) for f in fields(Settings)})
        for name in ("normalize_entities", "entity_vector_enabled", "source_labels", "hybrid_include_triples",
                     "resolve_provenance_aliases", "adaptive_triple_gating"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if type(self.graph_expansion_hops) is not int or self.graph_expansion_hops not in (1, 2):
            raise ValueError("graph_expansion_hops must be 1 or 2")
        for name in ("exclude_node_types", "exclude_entity_names", "exclude_execution_subtypes", "priority_relations"):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)) or any(not isinstance(s, str) or not s for s in value):
                raise ValueError(f"{name} must be a sequence of nonempty strings")
            object.__setattr__(self, name, tuple(value))
        for name in ("entity_exact_min", "entity_vector_top_k", "entity_batch_size", "second_hop_max_frontier_degree",
                     "second_hop_neighbors_per_frontier", "second_hop_edge_limit", "hybrid_pr_per_document",
                     "hybrid_rrf_constant", "short_query_max_chars"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.hybrid_text_floor) is not int or not 0 <= self.hybrid_text_floor <= self.final_top_k:
            raise ValueError("hybrid_text_floor must be between 0 and final_top_k")
        for name in ("edge_location_weight", "seed_location_weight", "neighbor_location_weight", "w_text", "w_kg"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        if self.edge_location_weight <= max(self.seed_location_weight, self.neighbor_location_weight):
            raise ValueError("edge_location_weight must exceed both node location weights")


def normalize_entity(text, *, domain_aliases=True):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\s*([#号级段])\s*", r"\1", text)
    text = re.sub(r"第\s+", "第", text)
    text = NUMERIC_TOKEN.sub(lambda m: m[0].translate(NORMAL_NUMBERS), text)

    def abbreviation(match):
        code, number = match.groups()
        if code == "igv":
            return "进气导叶" + (number or "")
        device, blade = BLADE_GROUPS[code]
        return (f"第{number}级" if number else "") + device + blade

    if domain_aliases:
        text = ABBREVIATION.sub(abbreviation, text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"#(\d+)号?|(\d+)#", lambda m: (m[1] or m[2]) + "号", text)
    text = text.replace("#", "号")
    if not domain_aliases:
        return text
    text = re.sub(r"(透平|压气机)第?(\d+)级([动静]叶)", r"第\2级\1\3", text)
    text = re.sub(r"(?<![第0-9])(\d+)级(?=(?:透平|压气机)[动静]叶)", r"第\1级", text)
    return re.sub(r"(?:进口|入口)导叶", "进气导叶", text).replace("靠表", "百分表")


def source_kind(filename, section=""):
    if PR_NAME.search(filename) or section == "PR工单":
        return "field_pr"
    if "大修手册" in filename:
        return "overhaul_manual"
    return "unclassified"


def pr_document_key(filename):
    name = Path(filename.replace("\\", "/")).stem
    name = re.sub(r"^[a-f0-9]{8}_", "", name, flags=re.I)
    return re.sub(r"\s+", "", RUN_SUFFIX.sub("", unicodedata.normalize("NFKC", name))).casefold()


def provenance_basename(filename):
    name = unicodedata.normalize("NFKC", filename.replace("\\", "/").rsplit("/", 1)[-1]).strip()
    return UPLOAD_PREFIX.sub("", RUN_SUFFIX.sub("", name))


def provenance_pr_number(filename):
    match = PR_NUMBER.search(provenance_basename(filename))
    return match.group().upper() if match else None


def document_only_pr_locations(value):
    try:
        mapping = json.loads(value) if value else {}
    except (TypeError, ValueError):
        return ()
    if not isinstance(mapping, dict):
        return ()
    return tuple(sorted(name for name, ids in mapping.items() if ids == [] and
                        Path(provenance_basename(name)).suffix.casefold() in (".md", ".txt") and
                        provenance_pr_number(name)))


class ProvenanceCatalog:
    """Resolve historical locations against the current ES point-in-time."""

    def __init__(self, files, chunk_counts):
        self.files = files
        self.by_document = defaultdict(set)
        self.by_pr_number = defaultdict(set)
        self.single_chunk_pr_txt = set()
        for filename, cids in files.items():
            self.by_document[pr_document_key(provenance_basename(filename))].add(filename)
            number = provenance_pr_number(filename)
            if number and provenance_basename(filename).lower().endswith(".txt") and cids == {"0"} and chunk_counts[filename] == 1:
                self.single_chunk_pr_txt.add(filename)
                self.by_pr_number[number].add(filename)

    @classmethod
    def from_snapshot(cls, clients):
        files, chunk_counts = defaultdict(set), Counter()
        paging = {}
        while True:
            hits = clients.search("es_provenance_manifest", size=512, sort=["_shard_doc"],
                                  source_includes=["source_files", "chunk_id"], query={"match_all": {}}, **paging)
            for hit in hits:
                source = hit["_source"]
                cid = source.get("chunk_id")
                names = source.get("source_files") or ()
                names = (names,) if isinstance(names, str) else names
                for name in set(names):
                    if isinstance(name, str) and name:
                        chunk_counts[name] += 1
                        if cid is not None:
                            files[name].add(str(cid))
            if len(hits) < 512:
                return cls(files, chunk_counts)
            paging = {"search_after": hits[-1]["sort"]}

    def resolve(self, location):
        name, cid = location
        basename = provenance_basename(name)
        extension = Path(basename).suffix.casefold()
        document = self.by_document.get(pr_document_key(basename), set())
        if cid is None and name in self.single_chunk_pr_txt:
            return (name, "0"), "document_only_single_chunk_txt"
        same_chunk = {(f, cid) for f in document if cid in self.files[f] and
                      Path(provenance_basename(f)).suffix.casefold() == extension}
        if len(same_chunk) == 1 and location not in same_chunk:
            return next(iter(same_chunk)), "document_key"
        if extension != ".md" and not (extension == ".txt" and cid is None):
            return None
        merged = document & self.single_chunk_pr_txt
        if len(merged) == 1:
            return (next(iter(merged)), "0"), "document_key_merged_txt"
        if merged:
            return None
        by_number = self.by_pr_number.get(provenance_pr_number(name), set())
        if len(by_number) == 1:
            return (next(iter(by_number)), "0"), "pr_number_merged_txt"
        return None


def unit_vector(vector):
    magnitude = math.sqrt(math.fsum(x * x for x in vector))
    if not magnitude or not math.isfinite(magnitude):
        raise ValueError("invalid embedding")
    return [x / magnitude for x in vector]


class ClientsV2(LiveClients):
    def open_text_snapshot(self):
        if self._pit_id is None:
            self._provenance_catalog = None
        return super().open_text_snapshot()

    def provenance_catalog(self):
        if self._pit_id is None:
            raise ServiceError("es_provenance_manifest", "snapshot_not_open")
        if self._provenance_catalog is None:
            self._provenance_catalog = ProvenanceCatalog.from_snapshot(self)
        return self._provenance_catalog

    def embed_entity_batch(self, names):
        cfg = self._maint_config()["embedding"]["remote_api"]
        try:
            with self._post("/embeddings", cfg, {"model": cfg["model_name"], "input": names}, "entity_embedding") as response:
                data = response.json()["data"]
            indices = [item["index"] for item in data]
            if sorted(indices) != list(range(len(names))):
                raise ValueError("invalid batch index")
            vectors = [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]
            if any(len(v) != EMBEDDING_DIMS or not all(type(x) in (float, int) and math.isfinite(x) for x in v)
                   for v in vectors):
                raise ValueError("invalid batch vector")
            return [unit_vector(v) for v in vectors]
        except (TypeError, ValueError, IndexError, KeyError) as error:
            raise service_error("entity_embedding", error) from None

    def embedding_cache_namespace(self):
        cfg = self._maint_config()["embedding"]["remote_api"]
        return cfg["model_name"] + ":" + hashlib.sha256(cfg["base_url"].encode()).hexdigest()


def allowed_entity(node, settings, excluded_names):
    return (node["entity_type"] not in settings.exclude_node_types
            and normalize_entity(node["name"]) not in excluded_names)


class EntityCatalog:
    def __init__(self, clients, settings, cache_dir=None):
        self.clients = clients
        self.settings = settings
        self.cache_dir = cache_dir
        self._excluded_names = {normalize_entity(name) for name in settings.exclude_entity_names}
        self._nodes = None
        self._names = None
        self._vectors = None

    @property
    def nodes(self):
        if self._nodes is None:
            rows = self.clients.graph_query("entity_catalog", ENTITY_CATALOG)
            self._nodes = {row["id"]: row for row in rows if row["name"] and row["name"].strip()}
        return self._nodes

    def allowed(self, node):
        return allowed_entity(node, self.settings, self._excluded_names)

    def exact(self, question):
        normalized_question = normalize_entity(question) if self.settings.normalize_entities else None
        stop = {normalize_entity(name) for name in STOP_ENTITIES}
        found = []
        for node in self.nodes.values():
            if not self.allowed(node):
                continue
            name = node["name"]
            normal = normalize_entity(name)
            if normal in stop or len(normal) < 2:
                continue
            if matches_entity(question, name):
                found.append((node, "literal"))
            elif normalized_question is not None and matches_entity(normalized_question, normal):
                found.append((node, "normalized"))
        return sorted(found, key=lambda item: (-len(normalize_entity(item[0]["name"])), item[1],
                                               item[0]["name"], item[0]["id"]))

    def _load_vectors(self, np):
        if self._vectors is not None:
            return self._names, self._vectors
        stop = {normalize_entity(name) for name in STOP_ENTITIES}
        names = sorted({n["name"] for n in self.nodes.values() if self.allowed(n)
                        and len(normalize_entity(n["name"])) >= 2 and normalize_entity(n["name"]) not in stop})
        if not names:
            return [], np.empty((0, EMBEDDING_DIMS), dtype=np.float32)
        cache = None
        if self.cache_dir is not None:
            namespace = self.clients.embedding_cache_namespace()
            cache_key = hashlib.sha256(json.dumps([namespace, names], ensure_ascii=False).encode()).hexdigest()
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache = self.cache_dir / f"entity-vectors-{cache_key}.npy"
            if cache.is_file():
                try:
                    vectors = np.load(cache, allow_pickle=False)
                    if (vectors.shape == (len(names), EMBEDDING_DIMS) and vectors.dtype == np.float32
                            and np.isfinite(vectors).all()
                            and np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)):
                        self._names, self._vectors = names, vectors
                        return names, vectors
                except (ValueError, OSError):
                    pass
        batches = []
        step = self.settings.entity_batch_size
        for offset in range(0, len(names), step):
            batches.extend(self.clients.embed_entity_batch(names[offset:offset + step]))
        vectors = np.asarray(batches, dtype=np.float32)
        if cache is not None:
            tmp = cache.with_name(f"{cache.stem}-{uuid4().hex}.npy")
            try:
                np.save(tmp, vectors, allow_pickle=False)
                os.replace(tmp, cache)
            finally:
                tmp.unlink(missing_ok=True)
        self._names, self._vectors = names, vectors
        return names, vectors

    def vector_candidates(self, query_vector, excluded_names):
        import numpy as np

        names, vectors = self._load_vectors(np)
        similarities = vectors @ np.asarray(unit_vector(query_vector), dtype=np.float32)
        found = sorted(((name, float(score)) for name, score in zip(names, similarities)
                        if normalize_entity(name) not in excluded_names), key=lambda item: (-item[1], item[0]))
        return found[:self.settings.entity_vector_top_k]


def ordered_edges(rows, seeds, nodes, cfg):
    valid = []
    excluded_names = {normalize_entity(name) for name in cfg.exclude_entity_names}
    for row in rows:
        h, t = row["head_id"], row["tail_id"]
        if any(n not in nodes or not allowed_entity(nodes[n], cfg, excluded_names) for n in (h, t)):
            continue
        subtype = (row.get("sub_type") or "").strip()
        primary = (row.get("main_type") or "").strip()
        semantic = (row.get("full_type") or "").strip()
        if (primary == "执行" or semantic.startswith("执行")) and any(
                x in subtype or x in semantic for x in cfg.exclude_execution_subtypes):
            continue
        record = relation_record(row)
        record.update(head_id=h, tail_id=t, source_files=row.get("source_files") or [])
        if cfg.resolve_provenance_aliases:
            record["document_only_pr_locations"] = document_only_pr_locations(row.get("locations"))
        priority = min((i for i, text in enumerate(cfg.priority_relations)
                        if any(text in value for value in (primary, subtype, semantic))),
                       default=len(cfg.priority_relations))
        both = h in seeds and t in seeds
        valid.append(((not both, priority, -len(record["locations"]), record["head"],
                       record["tail"], record["id"]), record))
    return [record for _, record in sorted(valid, key=lambda item: item[0])]


def weighted_hybrid(text, graph, cfg):
    branches = {"text_rag": text, "kg_rag": graph}
    scores = {"text_rag": cfg.w_text, "kg_rag": cfg.w_kg}
    joined = fuse(branches, cfg.hybrid_rrf_constant, "hybrid")
    scored = []
    for hit in joined:
        branch_ranks = {name: hit.ranks[name] for name in scores if name in hit.ranks}
        score = sum(scores[name] / (cfg.hybrid_rrf_constant + rank) for name, rank in branch_ranks.items())
        scored.append(((-score, min(branch_ranks.values()), hit.chunk.key), hit))
    scored.sort(key=lambda item: item[0])

    def text_head(hit):
        return hit.ranks.get("text_rag", 4) <= 3 and "kg_rag" not in hit.ranks

    promoted = [pair for pair in scored[6:] if text_head(pair[1])]
    if promoted:
        # Move only those text-only heads that would otherwise fall below sixth place.
        movable = [hit.chunk.key for _, hit in reversed(scored[:6]) if not text_head(hit)]
        displaced = set(movable[:len(promoted)])
        head = [pair for pair in scored[:6] if pair[1].chunk.key not in displaced] + promoted
        head_keys = {hit.chunk.key for _, hit in head}
        scored = head + [pair for pair in scored if pair[1].chunk.key not in head_keys]
    ranked = [Ranked(hit.chunk, {**hit.ranks, "hybrid": pos}, {**hit.scores, "hybrid": -key[0]})
              for pos, (key, hit) in enumerate(scored, 1)]
    counts = Counter()
    kept, required = set(), []

    def add(hit):
        key = hit.chunk.key
        docs = {pr_document_key(name) for name in hit.chunk.source_files
                if source_kind(name, hit.chunk.section_path) == "field_pr"}
        if key in kept or any(counts[d] >= cfg.hybrid_pr_per_document for d in docs):
            return False
        kept.add(key)
        counts.update(docs)
        return True

    for hit in text:
        if len(required) == cfg.hybrid_text_floor:
            break
        if add(hit):
            required.append(hit.chunk.key)
    for hit in ranked:
        if len(kept) == cfg.final_top_k:
            break
        add(hit)
    return ranked, [hit for hit in ranked if hit.chunk.key in kept], required


class QuestionRetrievalV2(QuestionRetrieval):
    def __init__(self, clients, settings, generation, question, catalog=None):
        super().__init__(clients, settings, generation, question, {"chunks": {}})
        self.catalog = catalog if catalog is not None else EntityCatalog(clients, settings)

    def _select_seeds(self, trace):
        exact = self.catalog.exact(self.question)
        matched = {node["id"]: node for node, _ in exact}
        types = {node["id"]: via for node, via in exact}
        normalized_names = {normalize_entity(node["name"]) for node, _ in exact}
        semantic = []
        if self.settings.entity_vector_enabled and len(normalized_names) < self.settings.entity_exact_min:
            try:
                semantic = self.catalog.vector_candidates(self.query_vector("graph"), normalized_names)
            except ServiceError as error:
                if not matched:
                    raise
                trace["entity_vector_error"] = {"stage": error.stage, "code": error.code}
        by_name = defaultdict(list)
        for node in self.catalog.nodes.values():
            if self.catalog.allowed(node):
                by_name[node["name"]].append(node)
        for name, _ in semantic:
            for node in by_name[name]:
                matched.setdefault(node["id"], node)
                types.setdefault(node["id"], "vector")
        trace["matched_entities"] = [{**node, "match_kind": types[node["id"]]} for node in matched.values()]
        trace["entity_vector_candidates"] = [{"name": n, "cosine": s} for n, s in semantic]
        names = list(dict.fromkeys(node["name"] for node in matched.values()))
        if not names:
            return []
        selected_names = self._select_entities(names, trace)
        trace["selected_entity_names"] = selected_names
        selected_norms = {normalize_entity(name) for name in selected_names}
        chosen = [node for node in matched.values() if normalize_entity(node["name"]) in selected_norms]
        trace["selected_entities"] = [{**node, "match_kind": types[node["id"]]} for node in chosen]
        return chosen

    def _expand(self, seeds, trace):
        seed_ids = {node["id"] for node in seeds}
        nodes = self.catalog.nodes
        cfg = self.settings
        rows = self.clients.graph_query("v2_hop1", INCIDENT_EDGES, ids=sorted(seed_ids))
        hop1 = ordered_edges(rows, seed_ids, nodes, cfg)[:cfg.max_graph_edges]
        first = list(dict.fromkeys(n for edge in hop1 for n in (edge["head_id"], edge["tail_id"])
                                   if n not in seed_ids))[:cfg.max_neighbors]
        second = []
        blocked = [n for n in first if nodes[n]["degree"] > cfg.second_hop_max_frontier_degree]
        if cfg.graph_expansion_hops == 2:
            frontier = set(first) - set(blocked)
            if frontier:
                raw = self.clients.graph_query("v2_hop2", INCIDENT_EDGES, ids=sorted(frontier))
                candidates = ordered_edges(raw, set(), nodes, cfg)
                first_ids = {edge["id"] for edge in hop1}
                limits = Counter()
                for edge in candidates:
                    endpoints = [n for n in dict.fromkeys((edge["head_id"], edge["tail_id"]))
                                 if n in frontier and limits[n] < cfg.second_hop_neighbors_per_frontier]
                    if edge["id"] in first_ids or not endpoints:
                        continue
                    limits.update(endpoints)
                    edge["via"] = [nodes[n]["name"] for n in endpoints]
                    second.append(edge)
                    if len(second) >= cfg.second_hop_edge_limit:
                        break
        for hop, edges in ((1, hop1), (2, second)):
            for edge in edges:
                edge["hop"] = hop
        trace["blocked_second_hop_frontier"] = [{"name": nodes[n]["name"], "degree": nodes[n]["degree"]}
                                                for n in blocked] if cfg.graph_expansion_hops == 2 else []
        reached = list(dict.fromkeys([*first, *(n for edge in second for n in (edge["head_id"], edge["tail_id"])
                                               if n not in seed_ids)]))
        trace["hop_edge_counts"] = {"1": len(hop1), "2": len(second)}
        return hop1 + second, [nodes[n] for n in reached]

    def _rank_locations(self, seeds, neighbors, edges, trace):
        counters = {"edge": Counter(), "seed": Counter(), "neighbor": Counter()}
        invalid = []
        for edge in edges:
            counters["edge"].update(tuple(pair) for pair in edge["locations"])
            if edge["invalid_locations"]:
                invalid.append(edge["id"])
        first_ids = {node_id for edge in edges if edge.get("hop") == 1
                     for node_id in (edge["head_id"], edge["tail_id"])}
        fallback_neighbors = ([node for node in neighbors if node["id"] in first_ids]
                              if len(counters["edge"]) < 30 else [])
        for group, nodes in (("seed", seeds), ("neighbor", fallback_neighbors)):
            for node in nodes:
                locations, malformed = parse_locations(node["locations"])
                counters[group].update(locations)
                if malformed:
                    invalid.append(node["id"])
        if self.settings.resolve_provenance_aliases:
            counters["edge"].update((name, None) for edge in edges for name in edge.get("document_only_pr_locations", ()))
            for group, nodes in (("seed", seeds), ("neighbor", fallback_neighbors)):
                counters[group].update((name, None) for node in nodes for name in document_only_pr_locations(node["locations"]))
        locations = set().union(*(c.keys() for c in counters.values()))
        chunks = self._retrieve_locations(locations if not self.settings.resolve_provenance_aliases
                                          else {pair for pair in locations if pair[1] is not None})
        exact, resolved = None, {}
        if self.settings.resolve_provenance_aliases:
            exact = {(name, chunk.chunk_id) for chunk in chunks if chunk.text.strip() for name in chunk.source_files} & locations
            unresolved = locations - exact
            index = self.clients.provenance_catalog()
            candidates = {location: match for location in sorted(unresolved, key=lambda pair: (pair[0], pair[1] or ""))
                          if (match := index.resolve(location))}
            targets = {target for target, _ in candidates.values()}
            by_key = {chunk.key: chunk for chunk in chunks}
            if targets - exact:
                by_key.update((chunk.key, chunk) for chunk in self._retrieve_locations(targets - exact))
            chunks = list(by_key.values())
            live = {(name, chunk.chunk_id) for chunk in chunks if chunk.text.strip() for name in chunk.source_files} & targets
            resolved = {src: (dst, via) for src, (dst, via) in candidates.items() if dst in live}
            for src, (dst, _) in resolved.items():
                for counter in counters.values():
                    if src in counter:
                        counter[dst] += counter.pop(src)
            trace.update(
                exact_matched_locations=len(exact), alias_resolved_locations=len(resolved),
                alias_resolved_document_only_locations=sum(src[1] is None for src in resolved),
                alias_resolved_samples=[{"original": src, "resolved": dst, "via": via}
                                        for src, (dst, via) in list(resolved.items())[:16]],
                alias_resolved_targets=[list(pair) for pair in sorted({dst for dst, _ in resolved.values()})],
                alias_resolved_edge_ids=sorted({edge["id"] for edge in edges if
                    any(tuple(pair) in resolved for pair in edge["locations"]) or
                    any((name, None) in resolved for name in edge.get("document_only_pr_locations", ()))}),
            )
        matched = set()
        usable = []
        weights = {"edge": self.settings.edge_location_weight, "seed": self.settings.seed_location_weight,
                   "neighbor": self.settings.neighbor_location_weight}
        active_locations = locations if exact is None else exact | {dst for dst, _ in resolved.values()}
        for chunk in chunks:
            pairs = {(name, chunk.chunk_id) for name in chunk.source_files} & active_locations
            if not pairs or not chunk.text.strip():
                continue
            matched.update(pairs)
            counts = {kind: sum(counter[pair] for pair in pairs) for kind, counter in counters.items()}
            weight = sum(weights[kind] * count for kind, count in counts.items())
            usable.append((chunk, counts, weight))
        missing = locations - matched - resolved.keys()
        usable.sort(key=lambda row: (-bool(row[1]["edge"]), -row[2], row[0].key))
        trace.update(requested_locations=len(locations), edge_locations=len(counters["edge"]),
                     seed_locations=len(counters["seed"]), neighbor_locations=len(counters["neighbor"]),
                     invalid_location_owners=invalid, unresolved_locations=len(missing),
                     located_chunks=len(usable), edge_located_chunks=sum(bool(row[1]["edge"]) for row in usable))
        if not usable:
            return [], "location_failure", "no_usable_source_chunks"

        query = unit_vector(self.query_vector("graph"))
        reranked = []
        for position, (chunk, counts, weight) in enumerate(usable[:self.settings.graph_rerank_top_k], 1):
            similarity = None
            if chunk.embedding and len(chunk.embedding) == len(query):
                try:
                    normed = unit_vector(chunk.embedding)
                    similarity = math.fsum(x * y for x, y in zip(query, normed))
                except (ValueError, TypeError):
                    pass
            score = None if similarity is None else similarity + 0.05 * math.log1p(weight)
            reranked.append(Ranked(chunk, {"location_priority": position},
                                   {"cosine": similarity, "rerank_score": score, "location_weight": weight,
                                    **{kind + "_occurrence": count for kind, count in counts.items()}}))
        if all(hit.scores["cosine"] is None for hit in reranked):
            raise ServiceError("graph_rerank", "no_valid_candidate_embeddings")
        reranked.sort(key=lambda hit: (hit.scores["rerank_score"] is None, -(hit.scores["rerank_score"] or 0),
                                       hit.ranks["location_priority"]))
        trace["semantic_rerank"] = [hit.record() for hit in reranked]
        trace["rerank_excluded_chunks"] = len(usable) - len(reranked)
        ranked = [Ranked(hit.chunk, {**hit.ranks, "kg_rag": pos}, hit.scores)
                  for pos, hit in enumerate(reranked[:self.settings.branch_top_k], 1)]
        return ranked, "location_partial" if missing or invalid else "ok", (
            "some_locations_unusable" if missing or invalid else None)

    def graph(self):
        start = perf_counter()
        trace = self.trace["graph"] = {}
        try:
            seeds = self._select_seeds(trace)
            if not seeds:
                return RetrievalResult([], [], "empty", "no_matching_entities")
            edges, neighbors = self._expand(seeds, trace)
            triples = unique_triples(edges)
            trace.update(relations=edges, neighbors=neighbors, triple_candidates=triples)
            ranked, status, reason = self._rank_locations(seeds, neighbors, edges, trace)
            trace["ranked"] = [hit.record() for hit in ranked]
            return RetrievalResult(ranked, triples, status, reason)
        finally:
            trace["elapsed_s"] = round(perf_counter() - start, 6)

    def run(self, mode):
        if mode != "hybrid":
            return super().run(mode)
        text = self._path("text")
        graph = self._path("graph")
        start = perf_counter()
        full, final, floor = weighted_hybrid(text.chunks, graph.chunks, self.settings)
        self.trace.update(hybrid=[hit.record() for hit in full], hybrid_final=[hit.record() for hit in final],
                          hybrid_text_floor_keys=floor, fusion_s=perf_counter() - start)
        if graph.status in ("location_partial", "location_failure"):
            status, reason = graph.status, graph.reason
        else:
            status, reason = ("ok", None) if final else ("empty", "both_paths_empty")
        include_triples = self.settings.hybrid_include_triples
        if self.settings.adaptive_triple_gating:
            include_triples = len(self.question.strip()) <= self.settings.short_query_max_chars
            self.trace["adaptive_triple_gate"] = {
                "query_chars": len(self.question.strip()), "threshold": self.settings.short_query_max_chars,
                "include_triples": include_triples,
            }
        return RetrievalResult(final, graph.triples if include_triples else [], status, reason)

    def expanded_record(self, mode):
        record = self.record_for(mode)
        if mode == "hybrid" and "hybrid_final" in self.trace:
            for name in ("hybrid_final", "hybrid_text_floor_keys"):
                record[name] = self.trace[name]
        return record


def build_context_v2(result, settings, question):
    labeled = []
    labels = {"field_pr": "现场PR案例", "overhaul_manual": "大修手册", "unclassified": "未分类来源"}
    for hit in result.chunks:
        chunk = hit.chunk
        if settings.source_labels:
            filenames = tuple(f"[{labels[source_kind(f, chunk.section_path)]}] {f}" for f in chunk.source_files)
            chunk = replace(chunk, source_files=filenames or ("[未分类来源]",))
        labeled.append(replace(hit, chunk=chunk))
    context = pack_context(labeled, result.triples, settings)
    messages = prompt_messages(question, context["text"])
    if settings.source_labels:
        messages[0]["content"] = SYSTEM_PROMPT_V2
    return context, messages

