"""Local two-point ruler marking tool for uncalibrated M2 sample photos.

Serves a 100% local HTML5 canvas UI on ``127.0.0.1:8765`` (no external URLs,
no biometric data ever leaves this machine). Lists all uncalibrated photos
from ``data/m2_outputs/summary.json`` (where ``ppi_source`` is not
``ruler_auto`` or ``ruler_manual``) so the user can click two ruler marks,
enter the physical distance in mm, and save directly to
``data/samples/ruler_points.json``.

Usage:
    .venv/bin/python scripts/mark_ruler_points.py
    .venv/bin/python scripts/mark_ruler_points.py --port 8765
    .venv/bin/python scripts/mark_ruler_points.py --all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class SavePointRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    x1: float
    y1: float
    x2: float
    y2: float
    mm: float = Field(..., gt=0.0)

    @field_validator("x1", "y1", "x2", "y2", "mm")
    @classmethod
    def must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Calibration coordinates and distance must be finite numbers.")
        return value


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Local Ruler Point Marker (M2)</title>
<style>
  :root {
    --bg: #111317;
    --panel: #191d24;
    --border: #2c3340;
    --text: #eef1f5;
    --muted: #98a2b3;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: grid;
    grid-template-columns: 340px 1fr;
    min-height: 100vh;
  }
  aside {
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  h1 { font-size: 16px; margin: 0; }
  .sub { font-size: 12px; color: var(--muted); line-height: 1.4; }
  .badge {
    display: inline-block;
    padding: 3px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }
  .badge-ok { background: rgba(52,211,153,.15); color: var(--ok); border: 1px solid rgba(52,211,153,.4); }
  .badge-warn { background: rgba(251,191,36,.15); color: var(--warn); border: 1px solid rgba(251,191,36,.4); }
  .list {
    max-height: 240px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #12151b;
  }
  .item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 10px;
    font-size: 12px;
    border-bottom: 1px solid #202530;
    cursor: pointer;
  }
  .item:last-child { border-bottom: none; }
  .item.active { background: rgba(56,189,248,.16); color: #fff; }
  .item .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--warn); flex-shrink: 0; }
  .item.done .dot { background: var(--ok); }
  .card {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    background: #141820;
    font-size: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  label { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  input[type="number"] {
    width: 110px;
    padding: 5px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #0e1014;
    color: var(--text);
    font-size: 13px;
  }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
  button {
    padding: 8px 11px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #232936;
    color: var(--text);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  button:hover { background: #2d3546; }
  button.primary { background: #0284c7; border-color: #0284c7; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .status { font-size: 12px; min-height: 18px; color: var(--ok); }
  .status.err { color: var(--danger); }
  main {
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 16px;
    overflow: auto;
  }
  .toolbar {
    width: 100%;
    max-width: 1100px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    font-size: 13px;
  }
  .canvas-wrap {
    position: relative;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    background: #000;
    line-height: 0;
  }
  canvas#mainCanvas {
    max-width: calc(100vw - 388px);
    max-height: calc(100vh - 96px);
    cursor: crosshair;
    display: block;
  }
  canvas#loupe {
    width: 168px;
    height: 168px;
    border: 2px solid var(--accent);
    border-radius: 8px;
    background: #000;
    display: block;
    margin: 0 auto;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
</style>
</head>
<body>
<aside>
  <div>
    <h1>Ruler Point Marker (M2)</h1>
    <div class="sub">100% local tool. Click two clear tick marks on the ruler, enter the physical distance (mm), and save to <span class="mono">data/samples/ruler_points.json</span>.</div>
  </div>
  <div>
    <span id="progressBadge" class="badge badge-warn">0 / 0 saved</span>
  </div>
  <div class="list" id="photoList"></div>
  <div class="card">
    <div><strong>Loupe Magnifier (4×)</strong></div>
    <canvas id="loupe" width="168" height="168"></canvas>
    <div class="sub" style="text-align:center;">Hover over a millimeter tick for precision.</div>
  </div>
  <div class="card">
    <div><strong>Points (original px)</strong></div>
    <div class="mono" id="p1Read">P1: click on ruler</div>
    <div class="mono" id="p2Read">P2: click second mark</div>
    <div class="mono" id="spanRead">Span: —</div>
    <label>Distance (mm)
      <input type="number" id="mmInput" min="0.1" step="0.5" placeholder="e.g. 20" />
    </label>
    <div class="mono" id="ppiRead">Est. PPI: —</div>
    <div class="row">
      <button id="clearBtn" type="button">Clear Points</button>
      <button id="prevBtn" type="button">Prev</button>
      <button id="skipBtn" type="button">Next / Skip</button>
    </div>
    <button id="saveNextBtn" class="primary" type="button" disabled>Save &amp; Next</button>
    <div class="status" id="statusMsg"></div>
  </div>
</aside>
<main>
  <div class="toolbar">
    <div id="curTitle" class="mono">Loading...</div>
    <div id="curMeta" class="sub"></div>
  </div>
  <div class="canvas-wrap">
    <canvas id="mainCanvas"></canvas>
  </div>
</main>
<script>
(() => {
  const mainCanvas = document.getElementById("mainCanvas");
  const ctx = mainCanvas.getContext("2d");
  const loupeCanvas = document.getElementById("loupe");
  const lctx = loupeCanvas.getContext("2d");

  const photoList = document.getElementById("photoList");
  const progressBadge = document.getElementById("progressBadge");
  const curTitle = document.getElementById("curTitle");
  const curMeta = document.getElementById("curMeta");
  const p1Read = document.getElementById("p1Read");
  const p2Read = document.getElementById("p2Read");
  const spanRead = document.getElementById("spanRead");
  const ppiRead = document.getElementById("ppiRead");
  const mmInput = document.getElementById("mmInput");
  const clearBtn = document.getElementById("clearBtn");
  const prevBtn = document.getElementById("prevBtn");
  const skipBtn = document.getElementById("skipBtn");
  const saveNextBtn = document.getElementById("saveNextBtn");
  const statusMsg = document.getElementById("statusMsg");

  let photos = [];
  let savedMap = {};
  let idx = 0;
  let img = new Image();
  let imgLoaded = false;
  let p1 = null;
  let p2 = null;

  function setStatus(msg, isErr = false) {
    statusMsg.textContent = msg;
    statusMsg.className = isErr ? "status err" : "status";
  }

  function updateReadout() {
    p1Read.textContent = p1 ? `P1: (${p1[0].toFixed(1)}, ${p1[1].toFixed(1)})` : "P1: click on ruler";
    p2Read.textContent = p2 ? `P2: (${p2[0].toFixed(1)}, ${p2[1].toFixed(1)})` : "P2: click second mark";
    const mm = parseFloat(mmInput.value);
    if (p1 && p2) {
      const span = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
      spanRead.textContent = `Span: ${span.toFixed(2)} px`;
      if (Number.isFinite(mm) && mm > 0 && span > 0) {
        const ppi = (span / mm) * 25.4;
        ppiRead.textContent = `Est. PPI: ${ppi.toFixed(2)} (${(span / mm).toFixed(3)} px/mm)`;
        saveNextBtn.disabled = false;
      } else {
        ppiRead.textContent = "Est. PPI: enter mm > 0";
        saveNextBtn.disabled = true;
      }
    } else {
      spanRead.textContent = "Span: —";
      ppiRead.textContent = "Est. PPI: —";
      saveNextBtn.disabled = true;
    }
  }

  function renderMain() {
    if (!imgLoaded) return;
    mainCanvas.width = img.naturalWidth;
    mainCanvas.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0);

    const drawCross = (pt, label, color) => {
      const r = Math.max(10, Math.round(img.naturalWidth * 0.012));
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, Math.round(img.naturalWidth * 0.002));
      ctx.beginPath();
      ctx.moveTo(pt[0] - r, pt[1]); ctx.lineTo(pt[0] + r, pt[1]);
      ctx.moveTo(pt[0], pt[1] - r); ctx.lineTo(pt[0], pt[1] + r);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], r * 0.55, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = `bold ${Math.max(18, Math.round(img.naturalWidth * 0.02))}px sans-serif`;
      ctx.fillStyle = color;
      ctx.fillText(label, pt[0] + r * 0.7, pt[1] - r * 0.4);
      ctx.restore();
    };

    if (p1 && p2) {
      ctx.save();
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = Math.max(2, Math.round(img.naturalWidth * 0.002));
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]);
      ctx.stroke();
      ctx.restore();
    }
    if (p1) drawCross(p1, "P1", "#38bdf8");
    if (p2) drawCross(p2, "P2", "#fbbf24");
  }

  function renderList() {
    photoList.replaceChildren();
    let doneCount = 0;
    photos.forEach((p, i) => {
      const isDone = Boolean(savedMap[p.file]);
      if (isDone) doneCount++;
      const row = document.createElement("div");
      row.className = "item" + (i === idx ? " active" : "") + (isDone ? " done" : "");
      const name = document.createElement("span");
      name.textContent = p.file;
      const dot = document.createElement("span");
      dot.className = "dot";
      row.append(name, dot);
      row.onclick = () => loadPhoto(i);
      photoList.appendChild(row);
    });
    progressBadge.textContent = `${doneCount} / ${photos.length} saved`;
    progressBadge.className = (photos.length > 0 && doneCount === photos.length) ? "badge badge-ok" : "badge badge-warn";
  }

  function loadPhoto(i) {
    if (!photos.length) {
      curTitle.textContent = "No uncalibrated photos found.";
      return;
    }
    idx = (i + photos.length) % photos.length;
    const item = photos[idx];
    curTitle.textContent = `[${idx + 1}/${photos.length}] ${item.file}`;
    curMeta.textContent = `Previous: ${item.ppi_source || "unknown"} (${item.estimated_ppi ?? "n/a"} PPI)`;
    const existing = savedMap[item.file];
    if (existing) {
      p1 = [Number(existing.p1[0]), Number(existing.p1[1])];
      p2 = [Number(existing.p2[0]), Number(existing.p2[1])];
      mmInput.value = existing.mm;
      setStatus("Loaded saved calibration.");
    } else {
      p1 = null;
      p2 = null;
      setStatus("");
    }
    imgLoaded = false;
    img = new Image();
    img.onload = () => {
      imgLoaded = true;
      renderMain();
      updateReadout();
    };
    img.src = `/api/image/${encodeURIComponent(item.file)}`;
    renderList();
    updateReadout();
  }

  function toImageCoords(evt) {
    const rect = mainCanvas.getBoundingClientRect();
    const x = (evt.clientX - rect.left) * (mainCanvas.width / rect.width);
    const y = (evt.clientY - rect.top) * (mainCanvas.height / rect.height);
    return [x, y];
  }

  mainCanvas.addEventListener("mousemove", (evt) => {
    if (!imgLoaded) return;
    const [x, y] = toImageCoords(evt);
    const sample = 42; // 42x42 source -> 168x168 (4x)
    const sx = Math.max(0, Math.min(img.naturalWidth - sample, x - sample / 2));
    const sy = Math.max(0, Math.min(img.naturalHeight - sample, y - sample / 2));
    lctx.imageSmoothingEnabled = false;
    lctx.clearRect(0, 0, 168, 168);
    lctx.drawImage(img, sx, sy, sample, sample, 0, 0, 168, 168);
    lctx.strokeStyle = "rgba(56,189,248,0.85)";
    lctx.lineWidth = 1;
    lctx.beginPath();
    lctx.moveTo(84, 0); lctx.lineTo(84, 168);
    lctx.moveTo(0, 84); lctx.lineTo(168, 84);
    lctx.stroke();
  });

  mainCanvas.addEventListener("click", (evt) => {
    if (!imgLoaded) return;
    const pt = toImageCoords(evt);
    if (!p1 || (p1 && p2)) {
      p1 = pt;
      p2 = null;
    } else {
      p2 = pt;
    }
    renderMain();
    updateReadout();
  });

  mmInput.addEventListener("input", updateReadout);
  clearBtn.addEventListener("click", () => { p1 = null; p2 = null; renderMain(); updateReadout(); setStatus(""); });
  prevBtn.addEventListener("click", () => loadPhoto(idx - 1));
  skipBtn.addEventListener("click", () => loadPhoto(idx + 1));

  saveNextBtn.addEventListener("click", async () => {
    if (!p1 || !p2) return;
    const mm = parseFloat(mmInput.value);
    if (!Number.isFinite(mm) || mm <= 0) {
      setStatus("Enter a positive distance in mm.", true);
      return;
    }
    const item = photos[idx];
    const resp = await fetch("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: item.file, x1: p1[0], y1: p1[1], x2: p2[0], y2: p2[1], mm }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      setStatus(data.detail || "Save failed.", true);
      return;
    }
    savedMap[item.file] = data.entry;
    setStatus(`Saved ${item.file} (${data.ppi.toFixed(2)} PPI)`);
    renderList();
    if (idx + 1 < photos.length) {
      loadPhoto(idx + 1);
    }
  });

  async function init() {
    const resp = await fetch("/api/state");
    const data = await resp.json();
    photos = data.photos;
    savedMap = data.saved;
    const firstUnsaved = photos.findIndex(p => !savedMap[p.file]);
    loadPhoto(firstUnsaved >= 0 ? firstUnsaved : 0);
  }
  init();
})();
</script>
</body>
</html>
"""


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ruler_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def build_app(
    *,
    samples_dir: Path,
    summary_path: Path,
    output_json: Path,
    include_all: bool = False,
) -> FastAPI:
    app = FastAPI(title="Local Ruler Point Marker (M2)")
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    def _load_saved() -> dict[str, Any]:
        if output_json.is_file():
            return json.loads(output_json.read_text(encoding="utf-8"))
        return {}

    def _list_target_photos() -> list[dict[str, Any]]:
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            items = summary.get("samples", [])
            if include_all:
                return [i for i in items if (samples_dir / i["file"]).is_file()]
            return [
                i
                for i in items
                if i.get("ppi_source") not in {"ruler_auto", "ruler_manual"}
                and (samples_dir / i["file"]).is_file()
            ]
        return [
            {"file": p.name, "ppi_source": "unknown", "estimated_ppi": None}
            for p in sorted(samples_dir.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        ]

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=HTML_PAGE)

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return {
            "photos": _list_target_photos(),
            "saved": _load_saved(),
            "output_json": str(output_json),
        }

    @app.get("/api/image/{filename}")
    def get_image(filename: str) -> FileResponse:
        # Prevent path traversal and never serve non-image files (e.g. ruler_points.json)
        if Path(filename).name != filename or Path(filename).suffix.lower() not in SUPPORTED_EXTS:
            raise HTTPException(status_code=400, detail="Invalid image filename.")
        target = (samples_dir / filename).resolve()
        if not target.is_file() or target.parent != samples_dir.resolve():
            raise HTTPException(status_code=404, detail="Image not found.")
        return FileResponse(path=str(target))

    @app.post("/api/save")
    def save_point(body: SavePointRequest) -> dict[str, Any]:
        if Path(body.filename).name != body.filename or Path(body.filename).suffix.lower() not in SUPPORTED_EXTS:
            raise HTTPException(status_code=400, detail="Invalid image filename.")
        target = (samples_dir / body.filename).resolve()
        if not target.is_file() or target.parent != samples_dir.resolve():
            raise HTTPException(status_code=404, detail="Image not found.")
        span_px = ((body.x2 - body.x1) ** 2 + (body.y2 - body.y1) ** 2) ** 0.5
        if span_px <= 0.0:
            raise HTTPException(status_code=400, detail="Two ruler points must be distinct.")
        ppi = (span_px / body.mm) * 25.4
        saved = _load_saved()
        entry = {
            "p1": [round(body.x1, 2), round(body.y1, 2)],
            "p2": [round(body.x2, 2), round(body.y2, 2)],
            "mm": float(body.mm),
        }
        saved[body.filename] = entry
        _atomic_write_json(output_json, saved)
        return {"filename": body.filename, "entry": entry, "span_px": round(span_px, 2), "ppi": round(ppi, 2)}

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Local two-point ruler marking tool (M2).")
    parser.add_argument("--samples-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--summary", type=Path, default=Path("data/m2_outputs/summary.json"))
    parser.add_argument("--output-json", type=Path, default=Path("data/samples/ruler_points.json"))
    parser.add_argument("--all", action="store_true", help="Show all photos instead of only uncalibrated ones.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    app = build_app(
        samples_dir=args.samples_dir,
        summary_path=args.summary,
        output_json=args.output_json,
        include_all=args.all,
    )
    print(f"Ruler Point Marker running locally at http://{args.host}:{args.port}")
    print(f"Saving marks to {args.output_json} (Ctrl+C to stop)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
