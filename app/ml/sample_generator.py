from pathlib import Path
from typing import Dict, List
import cv2
import numpy as np

from app.config import SAMPLES_DIR


SAMPLE_SCENARIOS: List[Dict[str, object]] = [
    {
        "id": "coastal_hurricane",
        "name": "Coastal Harbor District — Category 4 Storm Surge",
        "disaster_type": "Hurricane / Flood",
        "location_name": "Galveston Coastal Sector 4",
        "center_lat": 29.3013,
        "center_lon": -94.7977,
        "description": "Pre- and post-hurricane aerial scene showing intact inland roofs, minor wind-scoured shingles, flooded/partially unroofed warehouses, and destroyed waterfront structures.",
        "seed": 42,
    },
    {
        "id": "urban_earthquake",
        "name": "Metro Central — M7.1 Seismic Event",
        "disaster_type": "Earthquake",
        "location_name": "Central Commercial Grid",
        "center_lat": 37.7749,
        "center_lon": -122.4194,
        "description": "Urban block before and after seismic shaking featuring collapsed mid-rise roofs, structural shear debris, and intact reinforced complexes.",
        "seed": 108,
    },
    {
        "id": "wildfire_wui",
        "name": "Pine Ridge WUI — Wildfire Perimeter",
        "disaster_type": "Wildfire",
        "location_name": "Pine Ridge Foothills",
        "center_lat": 39.7596,
        "center_lon": -121.6219,
        "description": "Wildland-urban interface neighborhood with scorched vegetation, burned-out footprints, heat-damaged roofs, and defended intact homes.",
        "seed": 314,
    },
]


def _draw_scene(scenario: Dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(scenario["seed"]))
    w, h = 960, 640
    dtype = str(scenario["disaster_type"]).lower()

    # Background terrain & road grid
    pre = np.zeros((h, w, 3), dtype=np.uint8)
    if "wildfire" in dtype:
        pre[:, :] = (52, 92, 54)  # green pine terrain
    elif "hurricane" in dtype:
        pre[:, :] = (76, 108, 72)
    else:
        pre[:, :] = (92, 98, 94)  # urban ground

    # Subtle terrain texture
    noise = rng.integers(-8, 9, size=(h, w, 3), dtype=np.int16)
    pre = np.clip(pre.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Roads
    road_color = (74, 78, 82)
    for ry in (150, 320, 490):
        cv2.rectangle(pre, (0, ry - 14), (w, ry + 14), road_color, -1)
        cv2.line(pre, (0, ry), (w, ry), (165, 170, 175), 1)
    for rx in (220, 480, 740):
        cv2.rectangle(pre, (rx - 14, 0), (rx + 14, h), road_color, -1)
        cv2.line(pre, (rx, 0), (rx, h), (165, 170, 175), 1)

    if "hurricane" in dtype:
        # Waterfront channel along the right/bottom-right
        cv2.rectangle(pre, (0, 540), (w, h), (118, 86, 48), -1)

    post = pre.copy()
    if "wildfire" in dtype:
        # Scorched vegetation backdrop in post
        scorch = np.full_like(post, (44, 48, 56))
        post = cv2.addWeighted(post, 0.35, scorch, 0.65, 0)
    elif "hurricane" in dtype:
        # Surge water & silt on lower half
        surge = np.full((h - 330, w, 3), (95, 84, 58), dtype=np.uint8)
        post[330:h, :] = cv2.addWeighted(post[330:h, :], 0.45, surge, 0.55, 0)

    # Place 14 distinct buildings across 4 quadrants
    building_specs = [
        # (x, y, bw, bh, roof_color, damage_level: 0=none,1=minor,2=major,3=destroyed)
        (45, 35, 110, 76, (205, 210, 215), 0),
        (265, 40, 130, 72, (185, 195, 205), 1),
        (525, 38, 125, 78, (170, 120, 95), 0),
        (785, 42, 115, 75, (215, 218, 220), 2),
        (50, 190, 120, 90, (195, 185, 175), 1),
        (260, 188, 150, 88, (210, 215, 220), 3),
        (520, 192, 145, 86, (165, 180, 195), 2),
        (780, 195, 120, 85, (195, 200, 205), 0),
        (48, 360, 130, 90, (190, 195, 200), 2),
        (262, 365, 140, 84, (180, 135, 105), 3),
        (528, 362, 148, 92, (208, 212, 218), 3),
        (785, 368, 122, 82, (200, 205, 210), 1),
        (60, 520, 115, 78, (185, 190, 198), 0),
        (535, 518, 135, 76, (175, 185, 195), 2),
    ]

    for (x, y, bw, bh, color, dmg) in building_specs:
        # Pre-disaster clean roof + shadow + ridge line
        cv2.rectangle(pre, (x + 5, y + 5), (x + bw + 5, y + bh + 5), (38, 40, 42), -1)
        cv2.rectangle(pre, (x, y), (x + bw, y + bh), color, -1)
        cv2.rectangle(pre, (x, y), (x + bw, y + bh), (235, 238, 242), 2)
        cv2.line(pre, (x, y + bh // 2), (x + bw, y + bh // 2), (140, 145, 152), 2)

        # Post-disaster state
        if dmg == 0:
            cv2.rectangle(post, (x + 5, y + 5), (x + bw + 5, y + bh + 5), (38, 40, 42), -1)
            cv2.rectangle(post, (x, y), (x + bw, y + bh), color, -1)
            cv2.rectangle(post, (x, y), (x + bw, y + bh), (235, 238, 242), 2)
            cv2.line(post, (x, y + bh // 2), (x + bw, y + bh // 2), (140, 145, 152), 2)
        elif dmg == 1:
            cv2.rectangle(post, (x + 5, y + 5), (x + bw + 5, y + bh + 5), (38, 40, 42), -1)
            cv2.rectangle(post, (x, y), (x + bw, y + bh), color, -1)
            cv2.rectangle(post, (x, y), (x + bw, y + bh), (225, 228, 232), 2)
            # Minor tarp / roof patch / debris mark
            cv2.rectangle(
                post,
                (x + bw // 4, y + 6),
                (x + bw // 4 + bw // 3, y + bh // 2),
                (210, 130, 35),
                -1,
            )
        elif dmg == 2:
            # Major structural damage: half roof collapsed/exposed interior + debris
            cv2.rectangle(post, (x, y), (x + bw, y + bh), color, -1)
            collapse_x = x + bw // 2
            rubble = rng.integers(35, 135, size=(bh, bw - bw // 2, 3), dtype=np.uint8)
            post[y : y + bh, collapse_x : x + bw] = rubble
            cv2.line(post, (collapse_x, y), (collapse_x + 8, y + bh), (45, 42, 40), 3)
            cv2.rectangle(post, (x, y), (x + bw, y + bh), (95, 92, 90), 2)
        else:
            # Destroyed: complete rubble/charred footprint
            if "wildfire" in dtype:
                rubble = rng.integers(20, 62, size=(bh, bw, 3), dtype=np.uint8)
            else:
                rubble = rng.integers(45, 165, size=(bh, bw, 3), dtype=np.uint8)
            post[y : y + bh, x : x + bw] = rubble
            for _ in range(18):
                px1 = int(rng.integers(x, x + bw))
                py1 = int(rng.integers(y, y + bh))
                px2 = int(rng.integers(x, x + bw))
                py2 = int(rng.integers(y, y + bh))
                cv2.line(post, (px1, py1), (px2, py2), (48, 45, 42), 2)

    return pre, post


def ensure_sample_images() -> List[Dict[str, object]]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, object]] = []
    for sc in SAMPLE_SCENARIOS:
        sid = str(sc["id"])
        pre_path = SAMPLES_DIR / f"{sid}_pre.png"
        post_path = SAMPLES_DIR / f"{sid}_post.png"
        if not pre_path.exists() or not post_path.exists():
            pre, post = _draw_scene(sc)
            cv2.imwrite(str(pre_path), pre)
            cv2.imwrite(str(post_path), post)
        results.append(
            {
                **sc,
                "pre_url": f"/static/samples/{sid}_pre.png",
                "post_url": f"/static/samples/{sid}_post.png",
                "pre_path": str(pre_path),
                "post_path": str(post_path),
            }
        )
    return results
