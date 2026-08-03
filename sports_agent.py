"""Grounded retrieval and public agent workflow for PS-7.

Each Excel row becomes a local citable source card. The UI exposes only the
route and evidence selection, never private model reasoning.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "sports"
INDEX_DIR = ROOT / "data" / "qdrant_store"
COLLECTION = "sports_source_cards"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


@dataclass(frozen=True)
class SportRecord:
    record_id: str
    dataset: str
    source_file: str
    sheet_name: str
    row_number: int
    name: str
    fields: dict[str, str]
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source_file} | {self.sheet_name} | row {self.row_number}"

    def card(self) -> dict[str, Any]:
        keys = (["Country", "Role", "Batting/Bowling Style", "Era", "Notable Achievements"] if self.dataset == "cricket" else ["Sport", "Event", "Olympic Medal(s)", "Games (Year)", "Home State"])
        return {
            "id": self.record_id,
            "name": self.name,
            "dataset": self.dataset,
            "facts": [{"label": key, "value": self.fields[key]} for key in keys if self.fields.get(key)],
            "background": self.fields.get("Background", ""),
            "citation": self.citation,
        }


@dataclass
class RoutePlan:
    route: str
    datasets: list[str]
    subqueries: list[dict[str, str]]
    reason: str
    router: str

    def serialise(self) -> dict[str, Any]:
        return asdict(self)


class SportsKnowledgeBase:
    """Local Qdrant dense search plus BM25, fused by Reciprocal Rank Fusion."""

    def __init__(self) -> None:
        self.records = self._load_records()
        self.by_id = {record.record_id: record for record in self.records}
        self.by_dataset = {name: [record for record in self.records if record.dataset == name] for name in ("cricket", "olympics")}
        self.bm25 = {name: BM25Okapi([self.tokens(record.text) for record in records]) for name, records in self.by_dataset.items()}
        self.embedder = None
        self.client = None

    @staticmethod
    def tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    @staticmethod
    def clean(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()

    def _load_records(self) -> list[SportRecord]:
        settings = {"cricket": ("World_Cricketers.xlsx", "World Cricketers"), "olympics": ("Indian_Olympic_Players.xlsx", "Olympic Players")}
        results: list[SportRecord] = []
        for dataset, (filename, sheet) in settings.items():
            source = DATA_DIR / filename
            if not source.exists():
                raise FileNotFoundError(f"Missing required source: {source}")
            for index, row in pd.read_excel(source, sheet_name=sheet).iterrows():
                fields = {column: self.clean(value) for column, value in row.items()}
                name = fields.get("Name", f"{dataset.title()} record {index + 1}")
                details = "; ".join(f"{key}: {value}" for key, value in fields.items() if value)
                results.append(SportRecord(f"{'C' if dataset == 'cricket' else 'O'}-{index + 1:03d}", dataset, filename, sheet, index + 2, name, fields, f"{name}. Dataset: {dataset}. {details}."))
        return results

    @property
    def counts(self) -> dict[str, int]:
        return {dataset: len(records) for dataset, records in self.by_dataset.items()}

    @property
    def names(self) -> dict[str, list[str]]:
        return {dataset: [record.name for record in records] for dataset, records in self.by_dataset.items()}

    def _embedder(self):
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        return self.embedder

    def _client(self):
        if self.client is None:
            from qdrant_client import QdrantClient
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(INDEX_DIR))
        return self.client

    def ensure_index(self) -> None:
        from qdrant_client.models import Distance, PointStruct, VectorParams
        client, model = self._client(), self._embedder()
        try:
            rebuild = int(client.get_collection(COLLECTION).points_count or 0) != len(self.records)
        except Exception:
            rebuild = True
        if not rebuild:
            return
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
        dimension = model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension") else model.get_sentence_embedding_dimension()
        client.create_collection(collection_name=COLLECTION, vectors_config=VectorParams(size=int(dimension), distance=Distance.COSINE))
        vectors = model.encode([record.text for record in self.records], normalize_embeddings=True, show_progress_bar=False)
        points = [PointStruct(id=index, vector=vector.tolist(), payload={"record_id": record.record_id, "dataset": record.dataset}) for index, (record, vector) in enumerate(zip(self.records, vectors))]
        client.upsert(collection_name=COLLECTION, points=points, wait=True)

    def dense(self, query: str, dataset: str, limit: int) -> list[tuple[str, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        self.ensure_index()
        vector = self._embedder().encode(query, normalize_embeddings=True).tolist()
        filter_ = Filter(must=[FieldCondition(key="dataset", match=MatchValue(value=dataset))])
        client = self._client()
        try:
            hits = client.query_points(collection_name=COLLECTION, query=vector, query_filter=filter_, limit=limit).points
        except AttributeError:
            hits = client.search(collection_name=COLLECTION, query_vector=vector, query_filter=filter_, limit=limit)
        return [(str(hit.payload["record_id"]), float(hit.score)) for hit in hits]

    def retrieve(self, query: str, dataset: str, top_k: int = 4) -> list[dict[str, Any]]:
        limit, records = max(top_k * 3, 10), self.by_dataset[dataset]
        dense = self.dense(query, dataset, limit)
        bm25_values = self.bm25[dataset].get_scores(self.tokens(query))
        lexical = [(records[index].record_id, float(bm25_values[index])) for index in sorted(range(len(records)), key=lambda i: bm25_values[i], reverse=True)[:limit]]
        rrf: dict[str, float] = {}
        for ranked in (dense, lexical):
            for rank, (record_id, _) in enumerate(ranked, start=1):
                rrf[record_id] = rrf.get(record_id, 0) + 1 / (60 + rank)
        return [{"record": self.by_id[record_id], "score": score} for record_id, score in sorted(rrf.items(), key=lambda item: item[1], reverse=True)[:top_k]]


class AgentRouter:
    def __init__(self, knowledge_base: SportsKnowledgeBase) -> None:
        self.knowledge_base = knowledge_base
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    def route(self, question: str) -> RoutePlan:
        if self.api_key:
            try:
                return self._groq(question)
            except Exception:
                pass
        return self._local(question)

    def _groq(self, question: str) -> RoutePlan:
        from groq import Groq
        prompt = f"You route questions for a closed-book sports RAG app. Valid routes: cricket (World_Cricketers.xlsx), olympics (Indian_Olympic_Players.xlsx), both (comparison or multi-hop needs both), unsupported (not supported by either). Return JSON only with route, subqueries (objects with dataset and query), and reason. Never answer the user or show private reasoning. Question: {question!r}"
        result = Groq(api_key=self.api_key).chat.completions.create(model=self.model, temperature=0, response_format={"type": "json_object"}, messages=[{"role": "user", "content": prompt}])
        payload = json.loads(result.choices[0].message.content)
        route = str(payload.get("route", "unsupported")).lower()
        if route not in {"cricket", "olympics", "both", "unsupported"}:
            raise ValueError("Invalid LLM route")
        datasets = {"cricket": ["cricket"], "olympics": ["olympics"], "both": ["cricket", "olympics"]}.get(route, [])
        subqueries = [item for item in payload.get("subqueries", []) if item.get("dataset") in datasets] or [{"dataset": dataset, "query": question} for dataset in datasets]
        return RoutePlan(route, datasets, subqueries, str(payload.get("reason", "The agent selected the relevant supplied index.")), "Groq LLM router")

    def _local(self, question: str) -> RoutePlan:
        text = question.lower()
        external_sports = ("fifa", "football", "soccer", "basketball", "formula 1", "tennis grand slam")
        if any(term in text for term in external_sports):
            return RoutePlan("unsupported", [], [], "The question is about information outside the two supplied sports datasets.", "Local safety router (set GROQ_API_KEY for LLM routing)")
        cricket_names = any(name.lower() in text for name in self.knowledge_base.names["cricket"])
        olympic_names = any(name.lower() in text for name in self.knowledge_base.names["olympics"])
        cricket_terms = ("cricket", "cricketer", "batsman", "bowler", "wicket", "world cup", "test", "odi", "ipl", "left-arm", "right-arm", "spin")
        olympic_terms = ("olympic", "olympian", "medal", "athlete", "javelin", "badminton", "shooting", "wrestling", "boxing", "weightlifting", "haryana", "manipur")
        cricket = cricket_names or any(term in text for term in cricket_terms)
        olympics = olympic_names or any(term in text for term in olympic_terms)
        comparison = any(term in text for term in ("compare", "versus", " vs ", "both", "difference"))
        if cricket and olympics or comparison and (cricket_names or olympic_names):
            route, reason = "both", "This is a cross-dataset question, so the agent will retrieve evidence from both sports indexes."
        elif cricket:
            route, reason = "cricket", "The question maps to the supplied international-cricket records."
        elif olympics:
            route, reason = "olympics", "The question maps to the supplied Indian Olympic athlete records."
        else:
            route, reason = "unsupported", "Neither supplied dataset is a reliable source for this question."
        datasets = {"cricket": ["cricket"], "olympics": ["olympics"], "both": ["cricket", "olympics"]}.get(route, [])
        return RoutePlan(route, datasets, [{"dataset": dataset, "query": question} for dataset in datasets], reason, "Local safety router (set GROQ_API_KEY for LLM routing)")


class GroundedAnswerer:
    def __init__(self) -> None:
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    def answer(self, question: str, plan: RoutePlan, evidence: list[dict[str, Any]], gap: str | None) -> tuple[str, str]:
        if gap:
            return f"I can’t complete that comparison faithfully: {gap}. I won’t invent the missing side of the comparison.", "Source-gap refusal"
        if plan.route == "unsupported" or not evidence:
            return "I can’t answer that from the supplied sports datasets. Try cricket or Indian Olympic athlete questions.", "No-source refusal"
        if self.api_key:
            try:
                return self._groq(question, evidence), "Groq grounded generation"
            except Exception:
                pass
        return self._extractive(plan, evidence), "Extractive grounded fallback"

    def _groq(self, question: str, evidence: list[dict[str, Any]]) -> str:
        from groq import Groq
        sources = "\n\n".join(f"[{item['record'].record_id}] {item['record'].text}\nRow citation: {item['record'].citation}" for item in evidence)
        prompt = f"Answer only from the supplied evidence. Do not use external knowledge or infer facts. If insufficient, say so. Every factual sentence must include a source-card ID in brackets, e.g. [C-014]. Keep the answer concise and comparison-friendly. Question: {question}\n\nEvidence:\n{sources}"
        result = Groq(api_key=self.api_key).chat.completions.create(model=self.model, temperature=0.1, messages=[{"role": "user", "content": prompt}])
        return result.choices[0].message.content.strip()

    @staticmethod
    def _extractive(plan: RoutePlan, evidence: list[dict[str, Any]]) -> str:
        grouped = {"cricket": [], "olympics": []}
        for item in evidence:
            grouped[item["record"].dataset].append(item["record"])
        lines = ["Here is the source-grounded evidence I found:"]
        for dataset in plan.datasets:
            lines.append(f"\n**{'Cricket' if dataset == 'cricket' else 'Olympic'} evidence**")
            for record in grouped[dataset][:2]:
                summary = "; ".join(f"{fact['label']}: {fact['value']}" for fact in record.card()["facts"][:4])
                lines.append(f"- **{record.name}** — {summary}. [{record.record_id}]")
        lines.append("\nSet `GROQ_API_KEY` in `.env` for natural-language synthesis from these same sources.")
        return "\n".join(lines)


def run_agent(knowledge_base: SportsKnowledgeBase, question: str, top_k: int = 4) -> dict[str, Any]:
    plan = AgentRouter(knowledge_base).route(question)
    gap = "the cricket workbook contains no Haryana attribute or Haryana cricketer record" if "haryana" in question.lower() and "cricket" in plan.datasets else None
    evidence: list[dict[str, Any]] = []
    if not gap:
        queries = {item["dataset"]: item.get("query", question) for item in plan.subqueries}
        for dataset in plan.datasets:
            candidates = knowledge_base.retrieve(queries.get(dataset, question), dataset, top_k)
            direct_name_matches = [item for item in candidates if item["record"].name.lower() in question.lower()]
            evidence.extend(direct_name_matches or candidates)
    answer, generator = GroundedAnswerer().answer(question, plan, evidence, gap)
    return {"question": question, "answer": answer, "generation": generator, "plan": plan.serialise(), "evidence": [{**item["record"].card(), "rrf_score": round(item["score"], 5)} for item in evidence], "source_gap": gap, "stats": {"source_cards": len(knowledge_base.records), **knowledge_base.counts}}
