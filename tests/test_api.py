import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import OUTPUT_DIR, UPLOAD_DIR
from app.database import init_db
from app.main import app


@pytest.fixture()
def client(tmp_path: Path):
    test_db = tmp_path / "sitescan_test.db"
    init_db(test_db)
    app.state.db_path = test_db
    created_ids = []

    with TestClient(app) as tc:
        seeded = tc.get("/api/assessments").json()
        for item in seeded:
            created_ids.append(item["id"])
        yield tc, created_ids

    for aid in set(created_ids):
        shutil.rmtree(OUTPUT_DIR / aid, ignore_errors=True)
        shutil.rmtree(UPLOAD_DIR / aid, ignore_errors=True)


def test_dashboard_and_health(client):
    tc, _ = client
    resp = tc.get("/")
    assert resp.status_code == 200
    assert "SiteScan" in resp.text

    health = tc.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert "model" in data


def test_samples_and_sample_assessment_lifecycle(client):
    tc, created_ids = client
    samples_resp = tc.get("/api/samples")
    assert samples_resp.status_code == 200
    samples = samples_resp.json()
    assert len(samples) >= 3

    # Run sample assessment
    run_resp = tc.post(
        "/api/assess/sample",
        json={"sample_id": "urban_earthquake", "name": "API Earthquake Test"},
    )
    assert run_resp.status_code == 200
    assessment = run_resp.json()
    aid = assessment["id"]
    created_ids.append(aid)

    assert assessment["name"] == "API Earthquake Test"
    assert assessment["total_buildings"] >= 8
    assert len(assessment["buildings"]) == assessment["total_buildings"]

    # Priority ordering check
    scores = [b["priority_score"] for b in assessment["buildings"]]
    assert scores == sorted(scores, reverse=True)

    # Triage status update
    first_bld = assessment["buildings"][0]
    patch_resp = tc.patch(
        f"/api/assessments/{aid}/buildings/{first_bld['id']}",
        json={"triage_status": "Team Dispatched"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["triage_status"] == "Team Dispatched"

    # Invalid triage status rejected
    bad_patch = tc.patch(
        f"/api/assessments/{aid}/buildings/{first_bld['id']}",
        json={"triage_status": "InvalidStatus"},
    )
    assert bad_patch.status_code == 422

    # GeoJSON endpoint
    geo_resp = tc.get(f"/api/assessments/{aid}/geojson")
    assert geo_resp.status_code == 200
    geo = geo_resp.json()
    assert geo["type"] == "FeatureCollection"
    assert len(geo["features"]) == assessment["total_buildings"]

    # Downloadable reports
    csv_resp = tc.get(f"/api/assessments/{aid}/report/csv")
    assert csv_resp.status_code == 200
    assert "Building Code" in csv_resp.text
    assert "attachment" in csv_resp.headers["content-disposition"]

    json_resp = tc.get(f"/api/assessments/{aid}/report/json")
    assert json_resp.status_code == 200
    parsed = json.loads(json_resp.text)
    assert parsed["assessment"]["id"] == aid

    geojson_dl = tc.get(f"/api/assessments/{aid}/report/geojson")
    assert geojson_dl.status_code == 200
    assert "FeatureCollection" in geojson_dl.text

    # Delete assessment
    del_resp = tc.delete(f"/api/assessments/{aid}")
    assert del_resp.status_code == 200
    assert tc.get(f"/api/assessments/{aid}").status_code == 404


def test_custom_image_upload_and_validation(client, tmp_path: Path):
    tc, created_ids = client

    pre = np.full((360, 480, 3), (85, 95, 85), dtype=np.uint8)
    cv2.rectangle(pre, (80, 90), (200, 210), (220, 225, 230), -1)
    post = pre.copy()
    cv2.rectangle(post, (80, 90), (200, 210), (45, 40, 38), -1)

    pre_file = tmp_path / "pre_upload.png"
    post_file = tmp_path / "post_upload.png"
    cv2.imwrite(str(pre_file), pre)
    cv2.imwrite(str(post_file), post)

    with pre_file.open("rb") as f1, post_file.open("rb") as f2:
        resp = tc.post(
            "/api/assess",
            data={
                "name": "Upload Integration Test",
                "disaster_type": "Wildfire",
                "location_name": "North Ridge",
                "center_lat": "39.1234",
                "center_lon": "-121.5678",
            },
            files={
                "pre_image": ("pre_upload.png", f1, "image/png"),
                "post_image": ("post_upload.png", f2, "image/png"),
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    created_ids.append(data["id"])
    assert data["disaster_type"] == "Wildfire"
    assert data["total_buildings"] >= 1

    # Invalid file extension rejection
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not an image")
    with bad_file.open("rb") as fb, post_file.open("rb") as f2:
        bad_resp = tc.post(
            "/api/assess",
            data={"name": "Bad Upload"},
            files={
                "pre_image": ("notes.txt", fb, "text/plain"),
                "post_image": ("post_upload.png", f2, "image/png"),
            },
        )
    assert bad_resp.status_code == 400
