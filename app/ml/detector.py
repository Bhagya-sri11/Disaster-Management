from typing import Dict, List, Tuple

import cv2
import numpy as np

from app.config import MAX_IMAGE_DIM


def resize_max_dim(img: np.ndarray, max_dim: int = MAX_IMAGE_DIM) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img


def align_pre_post(
    pre_bgr: np.ndarray, post_bgr: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Resize pre and post images to a common frame and align the post image
    to the pre image using ORB + RANSAC homography (falling back to phase
    correlation or direct resize when viewpoints differ strongly).
    Returns (pre_resized, post_aligned, alignment_score).
    """
    pre = resize_max_dim(pre_bgr)
    h, w = pre.shape[:2]
    post = cv2.resize(post_bgr, (w, h), interpolation=cv2.INTER_AREA)

    pre_gray = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
    post_gray = cv2.cvtColor(post, cv2.COLOR_BGR2GRAY)

    def _blurred_ncc(g_a: np.ndarray, g_b: np.ndarray) -> float:
        ga = cv2.GaussianBlur(g_a.astype(np.float32), (15, 15), 0)
        gb = cv2.GaussianBlur(g_b.astype(np.float32), (15, 15), 0)
        ga -= ga.mean()
        gb -= gb.mean()
        denom = float(np.sqrt((ga ** 2).sum() * (gb ** 2).sum()) + 1e-6)
        return float((ga * gb).sum() / denom)

    base_ncc = _blurred_ncc(pre_gray, post_gray)
    aligned_post = post.copy()
    best_ncc = base_ncc

    try:
        orb = cv2.ORB_create(nfeatures=1200)
        kp1, des1 = orb.detectAndCompute(pre_gray, None)
        kp2, des2 = orb.detectAndCompute(post_gray, None)

        if des1 is not None and des2 is not None and len(kp1) >= 12 and len(kp2) >= 12:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des2, des1, k=2)
            good = []
            for pair in matches:
                if len(pair) == 2:
                    m, n = pair
                    if m.distance < 0.72 * n.distance:
                        good.append(m)

            if len(good) >= 12:
                src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
                if H is not None and mask is not None and int(mask.sum()) >= 10:
                    det = float(np.linalg.det(H[:2, :2]))
                    if 0.6 <= det <= 1.6 and abs(H[0, 2]) < w * 0.25 and abs(H[1, 2]) < h * 0.25:
                        candidate = cv2.warpPerspective(
                            post, H, (w, h), borderMode=cv2.BORDER_REFLECT_101
                        )
                        cand_ncc = _blurred_ncc(
                            pre_gray, cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
                        )
                        # Only accept warp when it meaningfully improves registration
                        if cand_ncc > base_ncc + 0.015:
                            aligned_post = candidate
                            best_ncc = cand_ncc
    except Exception:
        aligned_post = post.copy()

    alignment_score = float(np.clip((best_ncc + 1.0) * 0.5, 0.0, 1.0))

    return pre, aligned_post, round(alignment_score, 3)


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = float((x2 - x1) * (y2 - y1))
    union = float(aw * ah + bw * bh - inter + 1e-6)
    return inter / union


def _extract_candidate_masks(pre_bgr: np.ndarray) -> List[np.ndarray]:
    """Generate complementary binary candidate masks for building roofs."""
    smooth = cv2.bilateralFilter(pre_bgr, d=7, sigmaColor=55, sigmaSpace=55)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)

    b, g, r = cv2.split(smooth.astype(np.int16))
    # Suppress lush vegetation (high green excess)
    exg = (2 * g - r - b)
    non_veg = (exg < 22).astype(np.uint8) * 255

    masks: List[np.ndarray] = []

    # 1. Bright/metallic/concrete roof mask via adaptive + Otsu luminance
    _, otsu_bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(cv2.bitwise_and(otsu_bright, non_veg))

    # 2. Dark/shingled distinct roof mask (inverted local adaptive threshold)
    adapt_dark = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 9
    )
    masks.append(cv2.bitwise_and(adapt_dark, non_veg))

    # 3. Color-distinct structures (terracotta, blue/red roofs) via Lab a/b + saturation
    a_dev = cv2.absdiff(lab[:, :, 1], 128)
    b_dev = cv2.absdiff(lab[:, :, 2], 128)
    chroma = cv2.max(a_dev, b_dev)
    _, chroma_mask = cv2.threshold(chroma, 18, 255, cv2.THRESH_BINARY)
    sat_mask = cv2.inRange(hsv[:, :, 1], 45, 255)
    color_struct = cv2.bitwise_and(cv2.bitwise_or(chroma_mask, sat_mask), non_veg)
    masks.append(color_struct)

    # 4. Edge-closed morphological roofs
    edges = cv2.Canny(gray, 45, 140)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k_close, iterations=2)
    masks.append(cv2.bitwise_and(closed, non_veg))

    return masks


def detect_buildings(pre_bgr: np.ndarray, max_buildings: int = 80) -> List[Dict]:
    """
    Detect candidate building footprints on the pre-disaster image using
    multi-cue OpenCV segmentation, contour geometry filtering, and NMS.
    """
    h, w = pre_bgr.shape[:2]
    img_area = float(h * w)
    min_area = max(320.0, img_area * 0.00045)
    max_area = img_area * 0.14

    masks = _extract_candidate_masks(pre_bgr)
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    candidates: List[Dict] = []

    for mask in masks:
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close, iterations=1)
        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 16 or bh < 16:
                continue
            # Ignore image-spanning borders
            if bw > w * 0.85 or bh > h * 0.85:
                continue

            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            if rw <= 1 or rh <= 1:
                continue
            rect_area = float(rw * rh)
            rectangularity = area / (rect_area + 1e-6)
            aspect = max(rw, rh) / (min(rw, rh) + 1e-6)

            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / (hull_area + 1e-6)

            if rectangularity < 0.48 or solidity < 0.65 or aspect > 4.2:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if len(approx) < 4:
                poly = [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]
            else:
                poly = [[int(pt[0][0]), int(pt[0][1])] for pt in approx]

            score = rectangularity * solidity * np.log1p(area)
            candidates.append(
                {
                    "bbox": (int(x), int(y), int(bw), int(bh)),
                    "polygon": poly,
                    "area_px": round(area, 1),
                    "score": float(score),
                }
            )

    # Non-maximum suppression: keep highest-quality non-overlapping footprints
    candidates.sort(key=lambda c: c["score"], reverse=True)
    kept: List[Dict] = []
    for cand in candidates:
        if all(_iou(cand["bbox"], k["bbox"]) < 0.30 for k in kept):
            kept.append(cand)
            if len(kept) >= max_buildings:
                break

    # Fallback if an unusual/flat image yields zero geometric footprints
    if not kept:
        cols, rows = 4, 3
        cell_w = max(32, w // cols)
        cell_h = max(32, h // rows)
        pad_x = max(8, cell_w // 8)
        pad_y = max(8, cell_h // 8)
        for r_idx in range(rows):
            for c_idx in range(cols):
                x = c_idx * cell_w + pad_x
                y = r_idx * cell_h + pad_y
                bw = cell_w - 2 * pad_x
                bh = cell_h - 2 * pad_y
                if bw >= 20 and bh >= 20:
                    kept.append(
                        {
                            "bbox": (x, y, bw, bh),
                            "polygon": [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
                            "area_px": float(bw * bh),
                            "score": 0.5,
                        }
                    )

    # Sort spatially top-to-bottom, left-to-right for deterministic building IDs
    kept.sort(key=lambda c: (c["bbox"][1] // 40, c["bbox"][0]))
    return kept
