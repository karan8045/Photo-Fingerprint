"""Generate visual verification overlays for all ruler_auto detections.

Draws the detected span (P1 -> P2), interpolated 1 mm minor ticks, every 5th
and 10th major tick mark, and exact pixel/mm/PPI readout alongside a zoomed
ruler crop so the user can visually confirm every detected mark lands on an
actual millimeter line.

Does NOT modify any calibration code or thresholds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from photo_fp.capture.calibration import detect_ruler_scale_auto
from photo_fp.capture.segmentation import segment_finger


def _draw_ruler_overlay(image_bgr: np.ndarray, cal, filename: str) -> np.ndarray:
    full = image_bgr.copy()
    h, w = full.shape[:2]

    p1 = (float(cal.x1), float(cal.y1))
    p2 = (float(cal.x2), float(cal.y2))
    n_mm = int(round(cal.distance_mm))
    span_px = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    px_per_mm = span_px / max(cal.distance_mm, 1e-6)
    ppi = cal.pixels_per_inch()

    # Draw caliper span line
    cv2.line(
        full,
        (int(round(p1[0])), int(round(p1[1]))),
        (int(round(p2[0])), int(round(p2[1]))),
        (0, 255, 140),
        2,
        cv2.LINE_AA,
    )

    # Draw every detected 1 mm tick mark along the span (perpendicular crossbar)
    is_vertical = abs(p2[1] - p1[1]) >= abs(p2[0] - p1[0])
    for i in range(n_mm + 1):
        t = i / max(n_mm, 1)
        tx = p1[0] + t * (p2[0] - p1[0])
        ty = p1[1] + t * (p2[1] - p1[1])
        if i % 10 == 0:
            color = (255, 60, 255)  # magenta: 10 mm
            half_len = 28
            thickness = 2
        elif i % 5 == 0:
            color = (0, 220, 255)   # yellow: 5 mm
            half_len = 22
            thickness = 2
        else:
            color = (255, 255, 0)   # cyan: 1 mm
            half_len = 14
            thickness = 1

        if is_vertical:
            cv2.line(
                full,
                (int(round(tx - half_len)), int(round(ty))),
                (int(round(tx + half_len)), int(round(ty))),
                color,
                thickness,
                cv2.LINE_AA,
            )
            if i % 5 == 0:
                cv2.putText(
                    full,
                    f"{i}",
                    (int(round(tx + half_len + 6)), int(round(ty + 5))),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.line(
                full,
                (int(round(tx)), int(round(ty - half_len))),
                (int(round(tx)), int(round(ty + half_len))),
                color,
                thickness,
                cv2.LINE_AA,
            )

    # Bold endpoints P1 & P2
    for label, pt in (("P1", p1), ("P2", p2)):
        pt_i = (int(round(pt[0])), int(round(pt[1])))
        cv2.circle(full, pt_i, 7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(
            full,
            label,
            (max(4, pt_i[0] - 42), max(18, pt_i[1] + 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    # Build zoomed strip crop around the ruler
    margin_x = 120
    margin_y = 60
    x0 = max(0, int(min(p1[0], p2[0])) - margin_x)
    x1 = min(w, int(max(p1[0], p2[0])) + margin_x)
    y0 = max(0, int(min(p1[1], p2[1])) - margin_y)
    y1 = min(h, int(max(p1[1], p2[1])) + margin_y)
    zoom = full[y0:y1, x0:x1]

    # Fit full + zoomed side by side into uniform height 900 px
    target_h = 900
    full_w = max(1, int(round(full.shape[1] * (target_h / full.shape[0]))))
    full_rs = cv2.resize(full, (full_w, target_h), interpolation=cv2.INTER_AREA)
    zoom_w = max(1, int(round(zoom.shape[1] * (target_h / max(zoom.shape[0], 1)))))
    zoom_rs = cv2.resize(zoom, (zoom_w, target_h), interpolation=cv2.INTER_NEAREST if zoom.shape[0] < target_h else cv2.INTER_AREA)

    row = np.hstack([full_rs, np.full((target_h, 12, 3), 24, dtype=np.uint8), zoom_rs])
    banner_h = 68
    banner = np.full((banner_h, row.shape[1], 3), 18, dtype=np.uint8)
    line1 = (
        f"{filename}  |  ruler_auto: {ppi:.2f} PPI  |  "
        f"{px_per_mm:.3f} px/mm  |  span={span_px:.2f} px across {n_mm} mm"
    )
    line2 = (
        f"P1=({p1[0]:.1f}, {p1[1]:.1f})  P2=({p2[0]:.1f}, {p2[1]:.1f})  |  "
        "Cyan=1mm  Yellow=5mm  Magenta=10mm  (Verify marks align with physical ticks!)"
    )
    cv2.putText(banner, line1, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (90, 235, 145), 1, cv2.LINE_AA)
    cv2.putText(banner, line2, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 232), 1, cv2.LINE_AA)
    return np.vstack([banner, row])


def main() -> int:
    samples_dir = Path("data/samples")
    summary_path = Path("data/m2_outputs/summary.json")
    out_dir = Path("data/m2_ruler_auto_checks")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    auto_items = [s for s in summary["samples"] if s.get("ppi_source") == "ruler_auto"]

    records = []
    for item in auto_items:
        fname = item["file"]
        img_path = samples_dir / fname
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"SKIP unreadable: {fname}")
            continue
        seg = segment_finger(img_bgr)
        cal = detect_ruler_scale_auto(img_bgr, finger_mask=seg.mask)
        if cal is None:
            print(f"WARNING auto returned None on {fname}")
            continue
        overlay = _draw_ruler_overlay(img_bgr, cal, fname)
        out_path = out_dir / f"{Path(fname).stem}_ruler_check.png"
        cv2.imwrite(str(out_path), overlay)
        span_px = math.hypot(cal.x2 - cal.x1, cal.y2 - cal.y1)
        rec = {
            "file": fname,
            "p1": [round(cal.x1, 2), round(cal.y1, 2)],
            "p2": [round(cal.x2, 2), round(cal.y2, 2)],
            "distance_mm": cal.distance_mm,
            "span_px": round(span_px, 2),
            "px_per_mm": round(span_px / cal.distance_mm, 4),
            "estimated_ppi": round(cal.pixels_per_inch(), 2),
            "overlay_path": str(out_path),
        }
        records.append(rec)
        print(json.dumps(rec))

    (out_dir / "auto_checks.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} overlays to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
