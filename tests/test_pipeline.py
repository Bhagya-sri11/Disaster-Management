from pathlib import Path
import shutil
import cv2
import numpy as np

from app.config import DAMAGE_CLASSES, OUTPUT_DIR
from app.ml.damage_assessor import run_damage_assessment
from app.ml.detector import align_pre_post, detect_buildings
from app.ml.model_loader import DamageModelEngine
from app.ml.sample_generator import ensure_sample_images


def test_sample_generation_and_detection():
    samples = ensure_sample_images()
    assert len(samples) >= 3
    first = samples[0]
    pre = cv2.imread(str(first["pre_path"]))
    assert pre is not None
    footprints = detect_buildings(pre)
    assert len(footprints) >= 8


def test_alignment_with_shift():
    pre = np.zeros((320, 480, 3), dtype=np.uint8)
    cv2.rectangle(pre, (60, 60), (160, 140), (220, 220, 220), -1)
    cv2.rectangle(pre, (260, 150), (380, 240), (190, 200, 210), -1)
    # Shift post image by (8, 5) pixels
    M = np.float32([[1, 0, 8], [0, 1, 5]])
    post = cv2.warpAffine(pre, M, (480, 320))
    pre_a, post_a, score = align_pre_post(pre, post)
    assert pre_a.shape == post_a.shape
    assert 0.5 <= score <= 1.0


def test_damage_differentiation_intact_vs_destroyed(tmp_path: Path):
    pre = np.full((420, 600, 3), (75, 100, 75), dtype=np.uint8)
    # Building 1 (left): stays completely intact
    cv2.rectangle(pre, (60, 120), (190, 250), (215, 220, 225), -1)
    cv2.rectangle(pre, (60, 120), (190, 250), (245, 245, 245), 2)

    # Building 2 (right): turns into chaotic rubble
    cv2.rectangle(pre, (350, 120), (490, 250), (215, 220, 225), -1)
    cv2.rectangle(pre, (350, 120), (490, 250), (245, 245, 245), 2)

    post = pre.copy()
    rng = np.random.default_rng(7)
    post[120:250, 350:490] = rng.integers(25, 180, size=(130, 140, 3), dtype=np.uint8)

    pre_p = tmp_path / "pre.png"
    post_p = tmp_path / "post.png"
    cv2.imwrite(str(pre_p), pre)
    cv2.imwrite(str(post_p), post)

    aid = "test_diff_001"
    try:
        record, buildings = run_damage_assessment(
            pre_image_path=pre_p,
            post_image_path=post_p,
            name="Unit Test Scan",
            disaster_type="Earthquake",
            assessment_id=aid,
        )
        assert record["total_buildings"] >= 2
        assert record["is_trained_model"] is False
        assert "Demo" in record["model_disclaimer"]

        # Verify probability normalization & output artifacts
        for b in buildings:
            assert b["damage_class"] in DAMAGE_CLASSES
            assert 0.0 < b["confidence"] <= 1.0
            assert abs(sum(b["class_probs"].values()) - 1.0) < 0.02
            assert 0.0 <= b["priority_score"] <= 100.0

        # Left intact building should be No Damage; right rubble should be Major/Destroyed
        left_b = min(buildings, key=lambda b: b["bbox_x"])
        right_b = max(buildings, key=lambda b: b["bbox_x"])
        assert left_b["damage_class"] == "No Damage"
        assert right_b["damage_class"] in ("Major Damage", "Destroyed")
        assert right_b["priority_score"] > left_b["priority_score"]

        assert Path(record["annotated_image_path"]).exists()
        assert Path(record["heatmap_image_path"]).exists()
    finally:
        shutil.rmtree(OUTPUT_DIR / aid, ignore_errors=True)


def test_model_engine_reports_untrained_by_default(tmp_path: Path):
    engine = DamageModelEngine(model_path=tmp_path / "nonexistent.onnx")
    meta = engine.get_metadata()
    assert meta["is_trained_model"] is False
    assert meta["model_mode"] == "cv_demo_heuristic"
