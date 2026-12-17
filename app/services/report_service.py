import csv
import io
import json
from typing import Any, Dict

from app.config import DAMAGE_COLORS


def assessment_to_geojson(assessment: Dict[str, Any]) -> Dict[str, Any]:
    features = []
    for b in assessment.get("buildings", []):
        # GeoJSON coordinates use [lon, lat]
        ring = [[pt[1], pt[0]] for pt in b["geo_polygon"]]
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])

        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": b.get("id"),
                    "building_code": b["building_code"],
                    "damage_class": b["damage_class"],
                    "color": DAMAGE_COLORS[b["damage_class"]],
                    "confidence": b["confidence"],
                    "priority_score": b["priority_score"],
                    "priority_tier": b["priority_tier"],
                    "zone_name": b["zone_name"],
                    "estimated_area_m2": b["estimated_area_m2"],
                    "recommended_action": b["recommended_action"],
                    "triage_status": b["triage_status"],
                    "centroid_lat": b["centroid_lat"],
                    "centroid_lon": b["centroid_lon"],
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [ring],
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "metadata": {
            "assessment_id": assessment["id"],
            "name": assessment["name"],
            "disaster_type": assessment["disaster_type"],
            "model_mode": assessment["model_mode"],
            "is_trained_model": assessment["is_trained_model"],
        },
        "features": features,
    }


def assessment_to_csv(assessment: Dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Assessment ID",
            "Assessment Name",
            "Disaster Type",
            "Model Mode",
            "Building Code",
            "Zone",
            "Damage Class",
            "Confidence (%)",
            "Priority Score",
            "Priority Tier",
            "Estimated Area (m2)",
            "Centroid Lat",
            "Centroid Lon",
            "Triage Status",
            "Recommended Action",
        ]
    )
    for b in assessment.get("buildings", []):
        writer.writerow(
            [
                assessment["id"],
                assessment["name"],
                assessment["disaster_type"],
                assessment["model_mode"],
                b["building_code"],
                b["zone_name"],
                b["damage_class"],
                round(b["confidence"] * 100.0, 1),
                b["priority_score"],
                b["priority_tier"],
                b["estimated_area_m2"],
                b["centroid_lat"],
                b["centroid_lon"],
                b["triage_status"],
                b["recommended_action"],
            ]
        )
    return buf.getvalue()


def assessment_to_json_report(assessment: Dict[str, Any]) -> str:
    payload = {
        "report_type": "SiteScan Post-Disaster Building Damage & Emergency Response Report",
        "assessment": {
            k: v
            for k, v in assessment.items()
            if k not in ("pre_image_path", "post_image_path", "annotated_image_path", "heatmap_image_path")
        },
        "geojson": assessment_to_geojson(assessment),
    }
    return json.dumps(payload, indent=2)
