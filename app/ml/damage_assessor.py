from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple
import uuid

import cv2
import numpy as np

from app.config import (
    DAMAGE_BGR,
    DAMAGE_CLASSES,
    DEFAULT_AOI_CENTER,
    DEFAULT_PIXEL_DEG_LAT,
    DEFAULT_PIXEL_DEG_LON,
    OUTPUT_DIR,
    PRIORITY_WEIGHTS,
)
from app.ml.detector import align_pre_post, detect_buildings
from app.ml.model_loader import get_model_engine


def _match_illumination(pre_bgr: np.ndarray, post_bgr: np.ndarray) -> np.ndarray:
    """
    Gently normalize global L-channel median of post image to pre image in Lab
    space only when exposure differs noticeably, avoiding distortion from localized
    debris/burn scars.
    """
    pre_lab = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    post_lab = cv2.cvtColor(post_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    pre_med = float(np.median(pre_lab[:, :, 0]))
    post_med = float(np.median(post_lab[:, :, 0]))
    diff = pre_med - post_med

    if abs(diff) <= 8.0:
        return post_bgr

    shift = float(np.clip(diff * 0.65, -35.0, 35.0))
    post_lab[:, :, 0] = np.clip(post_lab[:, :, 0] + shift, 0, 255)
    return cv2.cvtColor(post_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _compute_ssim(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    a = gray_a.astype(np.float32)
    b = gray_b.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b2
    sigma_ab = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2) + 1e-6
    ssim_map = num / den
    return float(np.clip(ssim_map.mean(), -1.0, 1.0))


def _extract_change_metrics(
    pre_crop: np.ndarray, post_crop: np.ndarray, mask_crop: np.ndarray
) -> Dict[str, float]:
    pre_gray = cv2.cvtColor(pre_crop, cv2.COLOR_BGR2GRAY)
    post_gray = cv2.cvtColor(post_crop, cv2.COLOR_BGR2GRAY)

    ssim_val = _compute_ssim(pre_gray, post_gray)
    ssim_loss = float(np.clip(1.0 - max(0.0, ssim_val), 0.0, 1.0))

    # Edge structure comparison
    pre_edges = cv2.Canny(pre_gray, 50, 150) > 0
    post_edges = cv2.Canny(post_gray, 50, 150) > 0
    union_edges = float(np.logical_or(pre_edges, post_edges).sum() + 1e-5)
    inter_edges = float(np.logical_and(pre_edges, post_edges).sum())
    edge_disruption = float(np.clip(1.0 - (inter_edges / union_edges), 0.0, 1.0))

    # Perceptual color shift inside building polygon mask
    pre_lab = cv2.cvtColor(pre_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    post_lab = cv2.cvtColor(post_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    delta_e = np.sqrt(((pre_lab - post_lab) ** 2).sum(axis=2))
    valid = mask_crop > 0
    if int(valid.sum()) > 10:
        mean_de = float(delta_e[valid].mean())
        changed_frac = float((delta_e[valid] > 18.0).mean())
    else:
        mean_de = float(delta_e.mean())
        changed_frac = float((delta_e > 18.0).mean())
    color_shift = float(np.clip(mean_de / 65.0, 0.0, 1.0))

    # Texture chaos (Laplacian roughness spike or collapse)
    pre_lap = np.abs(cv2.Laplacian(pre_gray, cv2.CV_32F))
    post_lap = np.abs(cv2.Laplacian(post_gray, cv2.CV_32F))
    if int(valid.sum()) > 10:
        pre_tex = float(pre_lap[valid].mean())
        post_tex = float(post_lap[valid].mean())
    else:
        pre_tex = float(pre_lap.mean())
        post_tex = float(post_lap.mean())
    tex_ratio = abs(post_tex - pre_tex) / (max(pre_tex, post_tex) + 12.0)
    texture_chaos = float(np.clip(tex_ratio * 1.4, 0.0, 1.0))

    return {
        "ssim_loss": round(ssim_loss, 4),
        "edge_disruption": round(edge_disruption, 4),
        "color_shift": round(color_shift, 4),
        "texture_chaos": round(texture_chaos, 4),
        "changed_area_ratio": round(changed_frac, 4),
    }


def _heuristic_classify(metrics: Dict[str, float]) -> Dict[str, float]:
    """
    Deterministic multi-feature calibration mapping CV change metrics into
    4 damage-class probabilities when no trained ONNX disaster model is loaded.
    """
    severity = (
        0.34 * metrics["ssim_loss"]
        + 0.24 * metrics["changed_area_ratio"]
        + 0.18 * metrics["color_shift"]
        + 0.14 * metrics["edge_disruption"]
        + 0.10 * metrics["texture_chaos"]
    )

    # Gaussian-kernel prototype centers across the 4 ordinal damage states
    centers = {
        "No Damage": 0.10,
        "Minor Damage": 0.28,
        "Major Damage": 0.50,
        "Destroyed": 0.74,
    }
    sigma = 0.13
    logits = {
        cls: -((severity - center) ** 2) / (2.0 * sigma * sigma)
        for cls, center in centers.items()
    }
    max_l = max(logits.values())
    exp_vals = {cls: float(np.exp(val - max_l)) for cls, val in logits.items()}
    total = sum(exp_vals.values()) + 1e-8
    return {cls: round(val / total, 4) for cls, val in exp_vals.items()}


def _recommended_action(damage_class: str, disaster_type: str) -> str:
    d_lower = disaster_type.lower()
    if damage_class == "Destroyed":
        if "earthquake" in d_lower:
            return "Immediate USAR deployment, heavy rescue, and void-space search"
        if "fire" in d_lower or "wildfire" in d_lower:
            return "Hotspot suppression check, hazmat sweep, and perimeter cordon"
        if "flood" in d_lower or "hurricane" in d_lower:
            return "Swift-water/boat search, utility isolation, and structural cordon"
        return "Immediate Search & Rescue (USAR) dispatch and full safety cordon"
    if damage_class == "Major Damage":
        return "Dispatch structural assessment team; restrict occupancy & shut off gas/power"
    if damage_class == "Minor Damage":
        return "Schedule rapid safety inspection, debris clearance, and emergency tarping"
    return "Structure appears intact; verify utilities before clearing for re-entry"


def _pixel_to_geo(
    px: float, py: float, width: int, height: int, center_lat: float, center_lon: float
) -> Tuple[float, float]:
    lat = center_lat + ((height / 2.0) - py) * DEFAULT_PIXEL_DEG_LAT
    lon = center_lon + (px - (width / 2.0)) * DEFAULT_PIXEL_DEG_LON
    return round(lat, 6), round(lon, 6)


def _zone_for_centroid(cx: float, cy: float, width: int, height: int) -> str:
    ns = "N" if cy < height / 2.0 else "S"
    ew = "W" if cx < width / 2.0 else "E"
    return f"{ns}{ew} Quadrant"


def _render_annotated_image(
    post_bgr: np.ndarray, buildings: List[Dict[str, Any]]
) -> np.ndarray:
    canvas = post_bgr.copy()
    overlay = post_bgr.copy()

    for b in buildings:
        color = DAMAGE_BGR[b["damage_class"]]
        pts = np.array(b["polygon"], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], color)

    cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0, canvas)

    for b in buildings:
        color = DAMAGE_BGR[b["damage_class"]]
        pts = np.array(b["polygon"], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
        x, y = b["bbox_x"], b["bbox_y"]
        label = f"{b['building_code']} ({int(round(b['confidence'] * 100))}%)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ly = max(th + 6, y - 4)
        cv2.rectangle(canvas, (x, ly - th - 5), (x + tw + 8, ly + 3), color, -1)
        cv2.putText(
            canvas,
            label,
            (x + 4, ly - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def _render_heatmap_image(
    post_bgr: np.ndarray, buildings: List[Dict[str, Any]]
) -> np.ndarray:
    h, w = post_bgr.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)

    for b in buildings:
        weight = PRIORITY_WEIGHTS[b["damage_class"]] / 100.0
        if weight <= 0.0:
            weight = 0.08
        cx = int(b["bbox_x"] + b["bbox_w"] / 2)
        cy = int(b["bbox_y"] + b["bbox_h"] / 2)
        radius = max(35, int(max(b["bbox_w"], b["bbox_h"]) * 1.4))
        y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
        x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
        yy, xx = np.ogrid[y1:y2, x1:x2]
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        sigma2 = (radius * 0.48) ** 2
        blob = np.exp(-dist2 / (2.0 * sigma2)) * weight
        heat[y1:y2, x1:x2] = np.maximum(heat[y1:y2, x1:x2], blob.astype(np.float32))

    heat_norm = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
    alpha = np.clip(heat * 0.65, 0.0, 0.65)[..., None]
    blended = (post_bgr.astype(np.float32) * (1.0 - alpha) + heat_color.astype(np.float32) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def run_damage_assessment(
    pre_image_path: Path,
    post_image_path: Path,
    name: str,
    disaster_type: str = "General Disaster",
    location_name: str = "Assessment AOI",
    center_lat: float = DEFAULT_AOI_CENTER[0],
    center_lon: float = DEFAULT_AOI_CENTER[1],
    assessment_id: str | None = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Execute the complete SiteScan assessment pipeline:
    1. Load & align pre/post aerial imagery.
    2. Normalize illumination and detect building footprints.
    3. Classify damage into 4 categories with confidence scores.
    4. Compute emergency response priorities, zone breakdown, and overlays.
    """
    pre_bgr = cv2.imread(str(pre_image_path))
    post_bgr = cv2.imread(str(post_image_path))
    if pre_bgr is None or post_bgr is None:
        raise ValueError("Failed to decode one or both uploaded images.")

    pre_aligned, post_aligned, alignment_score = align_pre_post(pre_bgr, post_bgr)
    post_norm = _match_illumination(pre_aligned, post_aligned)
    h, w = pre_aligned.shape[:2]

    footprints = detect_buildings(pre_aligned)
    engine = get_model_engine()
    model_meta = engine.get_metadata()

    buildings: List[Dict[str, Any]] = []
    counts = {cls: 0 for cls in DAMAGE_CLASSES}
    zone_stats: Dict[str, Dict[str, Any]] = {}

    for idx, fp in enumerate(footprints, start=1):
        x, y, bw, bh = fp["bbox"]
        pad = 6
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)

        pre_crop = pre_aligned[y1:y2, x1:x2]
        post_crop = post_norm[y1:y2, x1:x2]

        mask_crop = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        shifted_poly = np.array([[pt[0] - x1, pt[1] - y1] for pt in fp["polygon"]], dtype=np.int32)
        cv2.fillPoly(mask_crop, [shifted_poly], 255)

        metrics = _extract_change_metrics(pre_crop, post_crop, mask_crop)

        onnx_probs = engine.predict_from_onnx(pre_crop, post_crop)
        if onnx_probs is not None:
            class_probs = onnx_probs
        else:
            class_probs = _heuristic_classify(metrics)

        damage_class = max(class_probs.items(), key=lambda item: item[1])[0]
        confidence = round(float(class_probs[damage_class]), 4)
        counts[damage_class] += 1

        # Approximate ground area (~0.25 m^2/px at standard drone/VHR resolution)
        estimated_area_m2 = round(float(fp["area_px"]) * 0.25, 1)
        size_bonus = min(10.0, estimated_area_m2 / 80.0) if damage_class != "No Damage" else 0.0
        base_weight = PRIORITY_WEIGHTS[damage_class]
        raw_priority = base_weight * (0.75 + 0.25 * confidence) + size_bonus
        priority_score = round(float(np.clip(raw_priority, 0.0, 100.0)), 1)

        if priority_score >= 80.0:
            priority_tier = "P1 - Critical"
        elif priority_score >= 55.0:
            priority_tier = "P2 - High"
        elif priority_score >= 20.0:
            priority_tier = "P3 - Moderate"
        else:
            priority_tier = "P4 - Low"

        cx = x + bw / 2.0
        cy = y + bh / 2.0
        centroid_lat, centroid_lon = _pixel_to_geo(cx, cy, w, h, center_lat, center_lon)
        geo_polygon = [
            list(_pixel_to_geo(pt[0], pt[1], w, h, center_lat, center_lon))
            for pt in fp["polygon"]
        ]
        zone_name = _zone_for_centroid(cx, cy, w, h)

        z = zone_stats.setdefault(
            zone_name,
            {
                "zone": zone_name,
                "total": 0,
                "affected": 0,
                "destroyed": 0,
                "major": 0,
                "minor": 0,
                "no_damage": 0,
                "avg_priority": 0.0,
                "_priority_sum": 0.0,
            },
        )
        z["total"] += 1
        z["_priority_sum"] += priority_score
        if damage_class != "No Damage":
            z["affected"] += 1
        if damage_class == "Destroyed":
            z["destroyed"] += 1
        elif damage_class == "Major Damage":
            z["major"] += 1
        elif damage_class == "Minor Damage":
            z["minor"] += 1
        else:
            z["no_damage"] += 1

        buildings.append(
            {
                "building_code": f"BLD-{idx:03d}",
                "bbox_x": int(x),
                "bbox_y": int(y),
                "bbox_w": int(bw),
                "bbox_h": int(bh),
                "polygon": fp["polygon"],
                "geo_polygon": geo_polygon,
                "centroid_lat": centroid_lat,
                "centroid_lon": centroid_lon,
                "area_px": float(fp["area_px"]),
                "estimated_area_m2": estimated_area_m2,
                "damage_class": damage_class,
                "confidence": confidence,
                "class_probs": class_probs,
                "change_metrics": metrics,
                "priority_score": priority_score,
                "priority_tier": priority_tier,
                "recommended_action": _recommended_action(damage_class, disaster_type),
                "zone_name": zone_name,
                "triage_status": "Pending Triage",
            }
        )

    buildings.sort(key=lambda b: b["priority_score"], reverse=True)

    aid = assessment_id or uuid.uuid4().hex[:12]
    out_dir = OUTPUT_DIR / aid
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_out = out_dir / "pre_aligned.png"
    post_out = out_dir / "post_aligned.png"
    ann_out = out_dir / "annotated.png"
    heat_out = out_dir / "heatmap.png"

    cv2.imwrite(str(pre_out), pre_aligned)
    cv2.imwrite(str(post_out), post_aligned)
    cv2.imwrite(str(ann_out), _render_annotated_image(post_aligned, buildings))
    cv2.imwrite(str(heat_out), _render_heatmap_image(post_aligned, buildings))

    total_b = len(buildings)
    mean_conf = round(
        sum(b["confidence"] for b in buildings) / total_b if total_b else 0.0, 4
    )
    overall_severity = round(
        sum(PRIORITY_WEIGHTS[b["damage_class"]] for b in buildings) / total_b
        if total_b
        else 0.0,
        1,
    )

    zone_list = []
    for z in zone_stats.values():
        z["avg_priority"] = round(z["_priority_sum"] / max(1, z["total"]), 1)
        del z["_priority_sum"]
        zone_list.append(z)
    zone_list.sort(key=lambda item: item["avg_priority"], reverse=True)

    affected_count = total_b - counts["No Damage"]
    p1_count = sum(1 for b in buildings if b["priority_tier"] == "P1 - Critical")
    p2_count = sum(1 for b in buildings if b["priority_tier"] == "P2 - High")

    summary = {
        "affected_buildings": affected_count,
        "affected_percentage": round((affected_count / total_b) * 100.0, 1) if total_b else 0.0,
        "p1_critical_count": p1_count,
        "p2_high_count": p2_count,
        "estimated_affected_area_m2": round(
            sum(b["estimated_area_m2"] for b in buildings if b["damage_class"] != "No Damage"), 1
        ),
        "zone_breakdown": zone_list,
        "top_priority_zone": zone_list[0]["zone"] if zone_list else "N/A",
        "response_brief": (
            f"Deploy primary USAR units to {zone_list[0]['zone']} first "
            f"({p1_count} Critical P1 and {p2_count} High P2 structures identified across {total_b} buildings)."
            if zone_list and (p1_count + p2_count) > 0
            else f"Low structural severity detected across {total_b} buildings; conduct routine verification."
        ),
    }

    assessment_record = {
        "id": aid,
        "name": name,
        "disaster_type": disaster_type,
        "location_name": location_name,
        "center_lat": float(center_lat),
        "center_lon": float(center_lon),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pre_image_path": str(pre_out),
        "post_image_path": str(post_out),
        "annotated_image_path": str(ann_out),
        "heatmap_image_path": str(heat_out),
        "image_width": int(w),
        "image_height": int(h),
        "model_name": str(model_meta["model_name"]),
        "model_mode": str(model_meta["model_mode"]),
        "is_trained_model": bool(model_meta["is_trained_model"]),
        "model_disclaimer": str(model_meta["model_disclaimer"]),
        "total_buildings": total_b,
        "no_damage_count": counts["No Damage"],
        "minor_damage_count": counts["Minor Damage"],
        "major_damage_count": counts["Major Damage"],
        "destroyed_count": counts["Destroyed"],
        "mean_confidence": mean_conf,
        "overall_severity_score": overall_severity,
        "alignment_score": alignment_score,
        "summary": summary,
    }

    return assessment_record, buildings
