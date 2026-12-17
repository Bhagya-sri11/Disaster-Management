from contextlib import asynccontextmanager
from pathlib import Path
import shutil
import uuid
from typing import Any, Dict, List

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    DB_PATH,
    DEFAULT_AOI_CENTER,
    OUTPUT_DIR,
    STATIC_DIR,
    TEMPLATES_DIR,
    UPLOAD_DIR,
)
from app.database import (
    delete_assessment,
    get_assessment,
    init_db,
    list_assessments,
    save_assessment,
    update_building_triage,
)
from app.ml.damage_assessor import run_damage_assessment
from app.ml.model_loader import get_model_engine
from app.ml.sample_generator import SAMPLE_SCENARIOS, ensure_sample_images
from app.schemas import SampleAssessRequest, TriageUpdateRequest
from app.services.report_service import (
    assessment_to_csv,
    assessment_to_geojson,
    assessment_to_json_report,
)


def _format_assessment_response(record: Dict[str, Any]) -> Dict[str, Any]:
    aid = record["id"]
    out = dict(record)
    out["pre_image_url"] = f"/outputs/{aid}/pre_aligned.png"
    out["post_image_url"] = f"/outputs/{aid}/post_aligned.png"
    out["annotated_image_url"] = f"/outputs/{aid}/annotated.png"
    out["heatmap_image_url"] = f"/outputs/{aid}/heatmap.png"
    return out


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_path = getattr(app.state, "db_path", DB_PATH)
    init_db(db_path)
    samples = ensure_sample_images()
    if not list_assessments(db_path) and samples:
        first = samples[0]
        record, buildings = run_damage_assessment(
            pre_image_path=Path(str(first["pre_path"])),
            post_image_path=Path(str(first["post_path"])),
            name=str(first["name"]),
            disaster_type=str(first["disaster_type"]),
            location_name=str(first["location_name"]),
            center_lat=float(first["center_lat"]),
            center_lon=float(first["center_lon"]),
        )
        save_assessment(record, buildings, db_path)
    yield


app = FastAPI(
    title="SiteScan – Post-Disaster Building Damage Assessment",
    description="AI-Powered Post-Disaster Building Damage Assessment & Emergency Response Prioritization System",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.db_path = DB_PATH

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _get_db(request: Request) -> Path:
    return getattr(request.app.state, "db_path", DB_PATH)


@app.get("/", response_class=HTMLResponse)
async def dashboard_home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/health")
async def health_check(request: Request):
    db_path = _get_db(request)
    return {
        "status": "ok",
        "assessments_count": len(list_assessments(db_path)),
        "model": get_model_engine().get_metadata(),
    }


@app.get("/api/samples")
async def get_samples():
    samples = ensure_sample_images()
    return [
        {
            "id": s["id"],
            "name": s["name"],
            "disaster_type": s["disaster_type"],
            "location_name": s["location_name"],
            "center_lat": s["center_lat"],
            "center_lon": s["center_lon"],
            "description": s["description"],
            "pre_url": s["pre_url"],
            "post_url": s["post_url"],
        }
        for s in samples
    ]


@app.get("/api/assessments")
async def api_list_assessments(request: Request) -> List[Dict[str, Any]]:
    db_path = _get_db(request)
    rows = list_assessments(db_path)
    return [_format_assessment_response(r) for r in rows]


@app.get("/api/assessments/{assessment_id}")
async def api_get_assessment(assessment_id: str, request: Request) -> Dict[str, Any]:
    db_path = _get_db(request)
    record = get_assessment(assessment_id, db_path)
    if not record:
        raise HTTPException(status_code=404, detail="Assessment not found")
    return _format_assessment_response(record)


@app.post("/api/assess")
async def api_assess_upload(
    request: Request,
    pre_image: UploadFile = File(...),
    post_image: UploadFile = File(...),
    name: str = Form("Custom Aerial Damage Scan"),
    disaster_type: str = Form("General Disaster"),
    location_name: str = Form("Disaster AOI"),
    center_lat: float = Form(DEFAULT_AOI_CENTER[0]),
    center_lon: float = Form(DEFAULT_AOI_CENTER[1]),
):
    pre_ext = Path(pre_image.filename or "pre.png").suffix.lower() or ".png"
    post_ext = Path(post_image.filename or "post.png").suffix.lower() or ".png"
    if pre_ext not in ALLOWED_IMAGE_EXTENSIONS or post_ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format. Allowed: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}",
        )

    aid = uuid.uuid4().hex[:12]
    upload_subdir = UPLOAD_DIR / aid
    upload_subdir.mkdir(parents=True, exist_ok=True)
    pre_path = upload_subdir / f"pre{pre_ext}"
    post_path = upload_subdir / f"post{post_ext}"

    with pre_path.open("wb") as f:
        shutil.copyfileobj(pre_image.file, f)
    with post_path.open("wb") as f:
        shutil.copyfileobj(post_image.file, f)

    try:
        record, buildings = run_damage_assessment(
            pre_image_path=pre_path,
            post_image_path=post_path,
            name=name.strip() or "Custom Aerial Damage Scan",
            disaster_type=disaster_type.strip() or "General Disaster",
            location_name=location_name.strip() or "Disaster AOI",
            center_lat=center_lat,
            center_lon=center_lon,
            assessment_id=aid,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    db_path = _get_db(request)
    save_assessment(record, buildings, db_path)
    saved = get_assessment(aid, db_path)
    return _format_assessment_response(saved)


@app.post("/api/assess/sample")
async def api_assess_sample(payload: SampleAssessRequest, request: Request):
    samples = ensure_sample_images()
    match = next((s for s in samples if s["id"] == payload.sample_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Sample scenario not found")

    record, buildings = run_damage_assessment(
        pre_image_path=Path(str(match["pre_path"])),
        post_image_path=Path(str(match["post_path"])),
        name=payload.name or str(match["name"]),
        disaster_type=payload.disaster_type or str(match["disaster_type"]),
        location_name=payload.location_name or str(match["location_name"]),
        center_lat=payload.center_lat if payload.center_lat is not None else float(match["center_lat"]),
        center_lon=payload.center_lon if payload.center_lon is not None else float(match["center_lon"]),
    )
    db_path = _get_db(request)
    save_assessment(record, buildings, db_path)
    saved = get_assessment(record["id"], db_path)
    return _format_assessment_response(saved)


@app.patch("/api/assessments/{assessment_id}/buildings/{building_id}")
async def api_update_building_triage(
    assessment_id: str,
    building_id: int,
    payload: TriageUpdateRequest,
    request: Request,
):
    db_path = _get_db(request)
    updated = update_building_triage(
        assessment_id=assessment_id,
        building_id=building_id,
        triage_status=payload.triage_status,
        db_path=db_path,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Building or assessment not found")
    return updated


@app.delete("/api/assessments/{assessment_id}")
async def api_delete_assessment(assessment_id: str, request: Request):
    db_path = _get_db(request)
    deleted = delete_assessment(assessment_id, db_path)
    if not deleted:
        raise HTTPException(status_code=404, detail="Assessment not found")
    for folder in (OUTPUT_DIR / assessment_id, UPLOAD_DIR / assessment_id):
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
    return {"deleted": True, "id": assessment_id}


@app.get("/api/assessments/{assessment_id}/geojson")
async def api_assessment_geojson(assessment_id: str, request: Request):
    db_path = _get_db(request)
    record = get_assessment(assessment_id, db_path)
    if not record:
        raise HTTPException(status_code=404, detail="Assessment not found")
    return JSONResponse(content=assessment_to_geojson(record))


@app.get("/api/assessments/{assessment_id}/report/{fmt}")
async def api_download_report(assessment_id: str, fmt: str, request: Request):
    db_path = _get_db(request)
    record = get_assessment(assessment_id, db_path)
    if not record:
        raise HTTPException(status_code=404, detail="Assessment not found")

    fmt_lower = fmt.lower()
    if fmt_lower == "csv":
        content = assessment_to_csv(record)
        return Response(
            content=content,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="sitescan_{assessment_id}_report.csv"'
            },
        )
    if fmt_lower == "json":
        content = assessment_to_json_report(record)
        return Response(
            content=content,
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="sitescan_{assessment_id}_report.json"'
            },
        )
    if fmt_lower == "geojson":
        import json

        content = json.dumps(assessment_to_geojson(record), indent=2)
        return Response(
            content=content,
            media_type="application/geo+json",
            headers={
                "Content-Disposition": f'attachment; filename="sitescan_{assessment_id}_footprints.geojson"'
            },
        )
    raise HTTPException(status_code=400, detail="Unsupported report format. Use csv, json, or geojson.")
