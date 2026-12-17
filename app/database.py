import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from app.config import DB_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS assessments (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                disaster_type TEXT NOT NULL,
                location_name TEXT NOT NULL,
                center_lat REAL NOT NULL,
                center_lon REAL NOT NULL,
                created_at TEXT NOT NULL,
                pre_image_path TEXT NOT NULL,
                post_image_path TEXT NOT NULL,
                annotated_image_path TEXT NOT NULL,
                heatmap_image_path TEXT NOT NULL,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                model_mode TEXT NOT NULL,
                is_trained_model INTEGER NOT NULL,
                model_disclaimer TEXT NOT NULL,
                total_buildings INTEGER NOT NULL,
                no_damage_count INTEGER NOT NULL,
                minor_damage_count INTEGER NOT NULL,
                major_damage_count INTEGER NOT NULL,
                destroyed_count INTEGER NOT NULL,
                mean_confidence REAL NOT NULL,
                overall_severity_score REAL NOT NULL,
                alignment_score REAL NOT NULL,
                summary_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS buildings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                assessment_id TEXT NOT NULL,
                building_code TEXT NOT NULL,
                bbox_x INTEGER NOT NULL,
                bbox_y INTEGER NOT NULL,
                bbox_w INTEGER NOT NULL,
                bbox_h INTEGER NOT NULL,
                polygon_json TEXT NOT NULL,
                geo_polygon_json TEXT NOT NULL,
                centroid_lat REAL NOT NULL,
                centroid_lon REAL NOT NULL,
                area_px REAL NOT NULL,
                estimated_area_m2 REAL NOT NULL,
                damage_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                class_probs_json TEXT NOT NULL,
                change_metrics_json TEXT NOT NULL,
                priority_score REAL NOT NULL,
                priority_tier TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                zone_name TEXT NOT NULL,
                triage_status TEXT NOT NULL DEFAULT 'Pending Triage',
                FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_buildings_assessment
                ON buildings(assessment_id);
            CREATE INDEX IF NOT EXISTS idx_buildings_priority
                ON buildings(assessment_id, priority_score DESC);
            """
        )


def save_assessment(
    assessment: Dict[str, Any],
    buildings: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
) -> None:
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO assessments (
                id, name, disaster_type, location_name, center_lat, center_lon,
                created_at, pre_image_path, post_image_path, annotated_image_path,
                heatmap_image_path, image_width, image_height, model_name, model_mode,
                is_trained_model, model_disclaimer, total_buildings, no_damage_count,
                minor_damage_count, major_damage_count, destroyed_count,
                mean_confidence, overall_severity_score, alignment_score, summary_json
            ) VALUES (
                :id, :name, :disaster_type, :location_name, :center_lat, :center_lon,
                :created_at, :pre_image_path, :post_image_path, :annotated_image_path,
                :heatmap_image_path, :image_width, :image_height, :model_name, :model_mode,
                :is_trained_model, :model_disclaimer, :total_buildings, :no_damage_count,
                :minor_damage_count, :major_damage_count, :destroyed_count,
                :mean_confidence, :overall_severity_score, :alignment_score, :summary_json
            )
            """,
            {
                **assessment,
                "is_trained_model": 1 if assessment["is_trained_model"] else 0,
                "summary_json": json.dumps(assessment["summary"]),
            },
        )

        for b in buildings:
            conn.execute(
                """
                INSERT INTO buildings (
                    assessment_id, building_code, bbox_x, bbox_y, bbox_w, bbox_h,
                    polygon_json, geo_polygon_json, centroid_lat, centroid_lon,
                    area_px, estimated_area_m2, damage_class, confidence,
                    class_probs_json, change_metrics_json, priority_score,
                    priority_tier, recommended_action, zone_name, triage_status
                ) VALUES (
                    :assessment_id, :building_code, :bbox_x, :bbox_y, :bbox_w, :bbox_h,
                    :polygon_json, :geo_polygon_json, :centroid_lat, :centroid_lon,
                    :area_px, :estimated_area_m2, :damage_class, :confidence,
                    :class_probs_json, :change_metrics_json, :priority_score,
                    :priority_tier, :recommended_action, :zone_name, :triage_status
                )
                """,
                {
                    "assessment_id": assessment["id"],
                    "building_code": b["building_code"],
                    "bbox_x": b["bbox_x"],
                    "bbox_y": b["bbox_y"],
                    "bbox_w": b["bbox_w"],
                    "bbox_h": b["bbox_h"],
                    "polygon_json": json.dumps(b["polygon"]),
                    "geo_polygon_json": json.dumps(b["geo_polygon"]),
                    "centroid_lat": b["centroid_lat"],
                    "centroid_lon": b["centroid_lon"],
                    "area_px": b["area_px"],
                    "estimated_area_m2": b["estimated_area_m2"],
                    "damage_class": b["damage_class"],
                    "confidence": b["confidence"],
                    "class_probs_json": json.dumps(b["class_probs"]),
                    "change_metrics_json": json.dumps(b["change_metrics"]),
                    "priority_score": b["priority_score"],
                    "priority_tier": b["priority_tier"],
                    "recommended_action": b["recommended_action"],
                    "zone_name": b["zone_name"],
                    "triage_status": b.get("triage_status", "Pending Triage"),
                },
            )


def _row_to_assessment(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["is_trained_model"] = bool(d["is_trained_model"])
    d["summary"] = json.loads(d.pop("summary_json"))
    return d


def _row_to_building(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["polygon"] = json.loads(d.pop("polygon_json"))
    d["geo_polygon"] = json.loads(d.pop("geo_polygon_json"))
    d["class_probs"] = json.loads(d.pop("class_probs_json"))
    d["change_metrics"] = json.loads(d.pop("change_metrics_json"))
    return d


def list_assessments(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM assessments ORDER BY created_at DESC"
        ).fetchall()
    return [_row_to_assessment(r) for r in rows]


def get_assessment(
    assessment_id: str, db_path: Path = DB_PATH
) -> Optional[Dict[str, Any]]:
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM assessments WHERE id = ?", (assessment_id,)
        ).fetchone()
        if not row:
            return None
        b_rows = conn.execute(
            "SELECT * FROM buildings WHERE assessment_id = ? ORDER BY priority_score DESC, id ASC",
            (assessment_id,),
        ).fetchall()
    result = _row_to_assessment(row)
    result["buildings"] = [_row_to_building(b) for b in b_rows]
    return result


def update_building_triage(
    assessment_id: str,
    building_id: int,
    triage_status: str,
    db_path: Path = DB_PATH,
) -> Optional[Dict[str, Any]]:
    with db_session(db_path) as conn:
        cur = conn.execute(
            "UPDATE buildings SET triage_status = ? WHERE id = ? AND assessment_id = ?",
            (triage_status, building_id, assessment_id),
        )
        if cur.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM buildings WHERE id = ? AND assessment_id = ?",
            (building_id, assessment_id),
        ).fetchone()
    return _row_to_building(row) if row else None


def delete_assessment(assessment_id: str, db_path: Path = DB_PATH) -> bool:
    with db_session(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM assessments WHERE id = ?", (assessment_id,)
        )
    return cur.rowcount > 0
