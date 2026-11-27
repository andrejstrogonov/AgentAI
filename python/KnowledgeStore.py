"""SQLite-based in-memory storage for the knowledge base and experiment log.

The wake-sleep engine keeps the working ontology in memory (KnowledgeBase)
and mirrors every fact, anomaly, mutation candidate and generation step into
a SQLite database (in memory by default). The store provides the relational
queries behind the experiment statistics and the figures of the paper.
"""

import json
import sqlite3
import time
from typing import Any, Dict, List, Optional, Set, Tuple


SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    type TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY,
    subject_id INTEGER NOT NULL,
    predicate TEXT NOT NULL,
    object_id INTEGER NOT NULL,
    confidence REAL DEFAULT 1.0,
    source TEXT DEFAULT '',
    phase TEXT DEFAULT 'wake',
    FOREIGN KEY (subject_id) REFERENCES entities(id),
    FOREIGN KEY (object_id) REFERENCES entities(id)
);
CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject_id);
CREATE INDEX IF NOT EXISTS idx_facts_object ON facts(object_id);
CREATE TABLE IF NOT EXISTS anomalies (
    id INTEGER PRIMARY KEY,
    type TEXT NOT NULL,
    description TEXT NOT NULL,
    resolved INTEGER DEFAULT 0,
    resolved_phase TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    project TEXT,
    mode TEXT,
    created_at TEXT,
    params TEXT
);
CREATE TABLE IF NOT EXISTS generations (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    generation INTEGER NOT NULL,
    candidates INTEGER,
    survivors INTEGER,
    best_score REAL,
    applied TEXT,
    facts_after INTEGER,
    anomalies_after INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE TABLE IF NOT EXISTS mutations (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    generation INTEGER,
    op TEXT,
    description TEXT,
    score REAL,
    survivor INTEGER DEFAULT 0,
    applied INTEGER DEFAULT 0,
    resolved TEXT,
    new_contradictions TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
CREATE TABLE IF NOT EXISTS kb_snapshots (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    phase TEXT NOT NULL,
    entities INTEGER,
    facts INTEGER,
    anomalies INTEGER,
    contradictions INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
"""


class KnowledgeStore:
    """A small relational store (in-memory SQLite by default)."""

    def __init__(self, db_path: str = ":memory:"):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._entity_cache: Dict[str, int] = {}
        self._synced_facts: Set[Tuple[str, str, str]] = set()

    def sync_kb(self, kb: Any) -> int:
        """Idempotently mirror a KnowledgeBase's facts into the relational store."""
        added = 0
        for fact in kb.facts:
            key = (fact["subject"], fact["predicate"], fact["object"])
            if key in self._synced_facts:
                continue
            self._synced_facts.add(key)
            self.add_fact(
                fact["subject"], fact["predicate"], fact["object"],
                confidence=fact.get("confidence", 1.0),
                source=fact.get("source", ""),
                phase=fact.get("phase", "wake"),
            )
            added += 1
        return added

    # ---------- entities / facts ----------

    def upsert_entity(self, name: str, type_: str) -> int:
        if name in self._entity_cache:
            return self._entity_cache[name]
        self.conn.execute(
            "INSERT INTO entities(name, type) VALUES(?, ?) "
            "ON CONFLICT(name) DO UPDATE SET type=excluded.type",
            (name, type_),
        )
        row = self.conn.execute("SELECT id FROM entities WHERE name=?", (name,)).fetchone()
        self._entity_cache[name] = row["id"]
        return row["id"]

    def entity_type(self, name: str) -> Optional[str]:
        row = self.conn.execute("SELECT type FROM entities WHERE name=?", (name,)).fetchone()
        return row["type"] if row else None

    def add_fact(
        self, subject: str, predicate: str, obj: str,
        confidence: float = 1.0, source: str = "", phase: str = "wake",
    ) -> int:
        subj_id = self.upsert_entity(subject, self._type_of(subject))
        obj_id = self.upsert_entity(obj, self._type_of(obj))
        cur = self.conn.execute(
            "INSERT INTO facts(subject_id, predicate, object_id, confidence, source, phase) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (subj_id, predicate, obj_id, confidence, source, phase),
        )
        self.conn.commit()
        return cur.lastrowid

    def facts(self, phase: Optional[str] = None) -> List[Dict[str, Any]]:
        query = (
            "SELECT f.id, s.name AS subject, f.predicate, o.name AS object, "
            "f.confidence, f.source, f.phase "
            "FROM facts f JOIN entities s ON s.id=f.subject_id "
            "JOIN entities o ON o.id=f.object_id"
        )
        if phase:
            query += " WHERE f.phase=?"
            rows = self.conn.execute(query, (phase,)).fetchall()
        else:
            rows = self.conn.execute(query).fetchall()
        return [dict(row) for row in rows]

    def facts_by_predicate(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT predicate, COUNT(*) AS total FROM facts GROUP BY predicate ORDER BY total DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    def facts_by_phase(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT phase, COUNT(*) AS total FROM facts GROUP BY phase ORDER BY phase"
        ).fetchall()
        return [dict(row) for row in rows]

    def count(self) -> Tuple[int, int]:
        entities = self.conn.execute("SELECT COUNT(*) AS n FROM entities").fetchone()["n"]
        facts = self.conn.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]
        return entities, facts

    @staticmethod
    def _type_of(name: str) -> str:
        for prefix in ("Module", "Function", "Class", "Constant", "Exception", "Name", "Entity"):
            if name.startswith(prefix + ":"):
                return prefix
        return "Entity"

    # ---------- anomalies ----------

    def set_anomalies(self, items: List[Dict[str, Any]], resolved_ids: Optional[set] = None) -> None:
        resolved_ids = resolved_ids or set()
        self.conn.execute("DELETE FROM anomalies")
        for item in items:
            self.conn.execute(
                "INSERT INTO anomalies(type, description, resolved, resolved_phase) VALUES(?, ?, ?, ?)",
                (item["type"], item["description"],
                 1 if item["description"] in resolved_ids else 0,
                 "sleep" if item["description"] in resolved_ids else None),
            )
        self.conn.commit()

    def anomalies(self, resolved: Optional[bool] = None) -> List[Dict[str, Any]]:
        if resolved is None:
            rows = self.conn.execute("SELECT * FROM anomalies ORDER BY id").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM anomalies WHERE resolved=? ORDER BY id", (int(resolved),)
            ).fetchall()
        return [dict(row) for row in rows]

    # ---------- experiment log ----------

    def start_run(self, name: str, project: str = "", mode: str = "wake-sleep",
                  params: Optional[Dict[str, Any]] = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs(name, project, mode, created_at, params) VALUES(?, ?, ?, ?, ?)",
            (name, project, mode, time.strftime("%Y-%m-%dT%H:%M:%S"),
             json.dumps(params or {}, ensure_ascii=False)),
        )
        self.conn.commit()
        return cur.lastrowid

    def log_generation(self, run_id: int, generation: int, candidates: int,
                       survivors: int, best_score: float, applied: Optional[str],
                       facts_after: int, anomalies_after: int) -> None:
        self.conn.execute(
            "INSERT INTO generations(run_id, generation, candidates, survivors, "
            "best_score, applied, facts_after, anomalies_after) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, generation, candidates, survivors, best_score,
             applied, facts_after, anomalies_after),
        )
        self.conn.commit()

    def log_mutation(self, run_id: int, generation: int, op: str, description: str,
                     score: float, survivor: bool, applied: bool,
                     resolved: List[str], new_contradictions: List[str]) -> None:
        self.conn.execute(
            "INSERT INTO mutations(run_id, generation, op, description, score, survivor, "
            "applied, resolved, new_contradictions) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, generation, op, description, score, int(survivor), int(applied),
             json.dumps(resolved, ensure_ascii=False),
             json.dumps(new_contradictions, ensure_ascii=False)),
        )
        self.conn.commit()

    def log_snapshot(self, run_id: int, phase: str, entities: int, facts: int,
                     anomalies: int, contradictions: int) -> None:
        self.conn.execute(
            "INSERT INTO kb_snapshots(run_id, phase, entities, facts, anomalies, contradictions) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (run_id, phase, entities, facts, anomalies, contradictions),
        )
        self.conn.commit()

    # ---------- statistics queries (figure data) ----------

    def generation_trajectory(self, run_id: int) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT generation, candidates, survivors, best_score, applied, "
            "facts_after, anomalies_after FROM generations WHERE run_id=? ORDER BY generation",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def mutations_by_op(self, run_id: int) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT op, COUNT(*) AS candidates, "
            "SUM(survivor) AS survivors, SUM(applied) AS applied "
            "FROM mutations WHERE run_id=? GROUP BY op ORDER BY candidates DESC",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def mutation_scores(self, run_id: int) -> List[float]:
        rows = self.conn.execute(
            "SELECT score FROM mutations WHERE run_id=?", (run_id,)
        ).fetchall()
        return [row["score"] for row in rows]

    def score_distribution(self, run_id: int, bins: List[float]) -> List[int]:
        scores = self.mutation_scores(run_id)
        counts = [0] * (len(bins) - 1)
        for score in scores:
            for i in range(len(bins) - 1):
                if bins[i] <= score < bins[i + 1]:
                    counts[i] += 1
                    break
        return counts

    def snapshot_trajectory(self, run_id: int) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT phase, entities, facts, anomalies, contradictions "
            "FROM kb_snapshots WHERE run_id=? ORDER BY id",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def dump(self) -> Dict[str, Any]:
        """Return the whole store as JSON-serializable data."""
        rows = self.conn.execute("SELECT name, type FROM entities ORDER BY name").fetchall()
        return {
            "entities": [dict(r) for r in rows],
            "facts": self.facts(),
            "anomalies": self.anomalies(),
            "runs": [dict(r) for r in self.conn.execute("SELECT * FROM runs ORDER BY id")],
            "generations": [dict(r) for r in self.conn.execute("SELECT * FROM generations ORDER BY id")],
            "mutations": [dict(r) for r in self.conn.execute("SELECT * FROM mutations ORDER BY id")],
            "kb_snapshots": [dict(r) for r in self.conn.execute("SELECT * FROM kb_snapshots ORDER BY id")],
        }

    def close(self) -> None:
        self.conn.close()
