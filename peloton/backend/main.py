"""FastAPI API router and app entry point for Peloton."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))

from backend.config import CORS_ORIGINS, FRONTEND_DIR
from backend.db.engine import PelotonEngine
from backend.model_runtime.loader import PelotonModelRuntime
from backend.services.analytics import PelotonAnalyticsService
from backend.services.jobs import PelotonJobManager
from peloton_ml.fuzzy import defuzzify, gaussmf, gbellmf, sigmf, trapmf, trimf
from peloton_ml.ga import run_peloton_ga

engine = PelotonEngine()
runtime = PelotonModelRuntime()
analytics = PelotonAnalyticsService(engine, runtime.fuzzy)
jobs = PelotonJobManager()

router = APIRouter(prefix="/api", tags=["Peloton API"])


class PredictReq(BaseModel):
    year: int = 2025
    stage_number: int = 12
    mode: str = "gc"  # gc or stage


class FuzzyReq(BaseModel):
    mode: str = "stage_difficulty"  # stage_difficulty or rider_type
    inputs: dict[str, float]
    defuzz_method: str = "centroid"


class GAReq(BaseModel):
    population_size: int = Field(26, ge=10, le=80)
    generations: int = Field(20, ge=5, le=60)
    mutation_rate: float = Field(0.18, ge=0.01, le=0.5)
    seed: int = 42
    stream: bool = True


class IngestReq(BaseModel):
    dataset_name: Optional[str] = None
    license_name: str = "User-provided open dataset"
    chunk_size: int = 50000


@router.get("/health")
def health():
    return {"status": "ok", "engine": engine.backend_name, "models_ready": runtime.ready, "manifest_version": runtime.manifest.get("version"), "warnings": runtime.warnings}


@router.get("/overview")
def overview():
    return analytics.get_overview()


@router.get("/search")
def search(q: str = Query(..., min_length=1)):
    return analytics.search_global(q)


@router.get("/editions")
def editions():
    return analytics.list_editions()


@router.get("/editions/{year}")
def edition_detail(year: int, classification: str = "official"):
    res = analytics.get_edition_detail(year, classification_mode=classification)
    if not res:
        raise HTTPException(status_code=404, detail=f"Edition {year} not found (note: no race in 1915–1918 or 1940–1946).")
    return res


@router.get("/stages/{stage_id}")
def stage_detail(stage_id: str):
    res = analytics.get_stage_detail(stage_id)
    if not res:
        raise HTTPException(status_code=404, detail=f"Stage '{stage_id}' not found.")
    return res


@router.get("/riders")
def riders(q: str = "", nationality: str = "", sort_by: str = "stage_wins", page: int = 1, page_size: int = 25):
    return analytics.list_riders(q=q, nationality=nationality, sort_by=sort_by, page=page, page_size=page_size)


@router.get("/riders/{rider_id}")
def rider_detail(rider_id: str):
    res = analytics.get_rider_detail(rider_id)
    if not res:
        raise HTTPException(status_code=404, detail=f"Rider '{rider_id}' not found.")
    return res


@router.get("/compare")
def compare(ids: str = Query(...)):
    id_list = [x.strip() for x in ids.split(",") if x.strip()]
    if len(id_list) < 2 or len(id_list) > 4:
        raise HTTPException(status_code=400, detail="Select between 2 and 4 riders to compare.")
    return analytics.compare_riders(id_list)


@router.get("/dominance")
def dominance(mode: str = "normalized"):
    return analytics.get_dominance(mode=mode)


@router.get("/difficulty")
def difficulty(year: int = 2025):
    ed = analytics.get_edition_detail(year)
    return ed["stages"] if ed else []


@router.post("/predict")
def predict(req: PredictReq):
    ed = analytics.get_edition_detail(req.year)
    if not ed or not ed["stages"]:
        raise HTTPException(status_code=404, detail=f"Edition {req.year} not found.")
    stage = next((s for s in ed["stages"] if s["stage_number"] == req.stage_number), ed["stages"][-1])
    # Build top-10 contenders from edition GC
    contenders = [
        {"rider_id": r["rider_id"], "name": r["name"], "nationality": r["nationality"], "pre_gc_rank": max(1, r["rank_original"]), "pre_gc_gap_min": r["gap_sec"] / 60.0, "pre_gc_gap_sec": r["gap_sec"]}
        for r in ed["final_gc"][:10]
    ]
    return {"edition_year": req.year, "stage": stage, "prediction": runtime.predict_contenders(contenders, stage, mode=req.mode)}


@router.get("/models")
def models():
    return {
        "ready": runtime.ready, "warnings": runtime.warnings, "manifest": runtime.manifest,
        "metrics": runtime.metrics, "experiments": runtime.experiments, "model_cards": runtime.model_cards,
        "fuzzy_params": runtime.fuzzy.params, "ga_summary": runtime.ga_results,
    }


@router.post("/fuzzy/evaluate")
def fuzzy_eval(req: FuzzyReq):
    if req.mode == "rider_type":
        return runtime.fuzzy.evaluate_rider_type(req.inputs)
    return runtime.fuzzy.evaluate_stage_difficulty(req.inputs, defuzz_method=req.defuzz_method)


@router.get("/functions")
def functions():
    x_mf = np.linspace(0, 100, 101)
    x_act = np.linspace(-6, 6, 121)
    sig = 1.0 / (1.0 + np.exp(-x_act))
    th = np.tanh(x_act)
    relu = np.maximum(0.0, x_act)
    lrelu = np.where(x_act > 0, x_act, 0.1 * x_act)
    agg = np.maximum(np.minimum(0.7, trimf(x_mf, [20, 45, 70])), np.minimum(0.92, trapmf(x_mf, [58, 74, 92, 100])))
    grad = np.linspace(2, 14, 61)
    grad_diff = np.clip(100.0 * (1.0 / (1.0 + np.exp(-0.55 * (grad - 7.5)))), 0, 100)
    ga_x = np.linspace(0, 1, 101)
    ga_fit = 0.52 + 0.24 * np.sin(3 * np.pi * ga_x) * np.exp(-1.1 * (ga_x - 0.65) ** 2) + 0.19 * np.exp(-24 * (ga_x - 0.71) ** 2)

    return {
        "membership": {"x": x_mf.tolist(), "trimf": np.round(trimf(x_mf, [20, 50, 80]), 4).tolist(), "trapmf": np.round(trapmf(x_mf, [15, 35, 65, 85]), 4).tolist(), "gaussmf": np.round(gaussmf(x_mf, [50, 14]), 4).tolist(), "gbellmf": np.round(gbellmf(x_mf, [16, 2.5, 50]), 4).tolist(), "sigmf": np.round(sigmf(x_mf, [0.15, 50]), 4).tolist()},
        "activations": {"x": np.round(x_act, 2).tolist(), "sigmoid": {"y": np.round(sig, 4).tolist(), "dy": np.round(sig * (1 - sig), 4).tolist()}, "tanh": {"y": np.round(th, 4).tolist(), "dy": np.round(1 - th ** 2, 4).tolist()}, "relu": {"y": np.round(relu, 4).tolist(), "dy": (x_act > 0).astype(float).tolist()}, "leaky_relu": {"y": np.round(lrelu, 4).tolist(), "dy": np.where(x_act > 0, 1.0, 0.1).tolist()}},
        "fuzzy_ops": {"x": x_mf.tolist(), "aggregated": np.round(agg, 4).tolist(), "centroid": round(defuzzify(x_mf, agg, "centroid"), 2), "bisector": round(defuzzify(x_mf, agg, "bisector"), 2), "mom": round(defuzzify(x_mf, agg, "mom"), 2)},
        "ga_landscape": {"x": np.round(ga_x, 3).tolist(), "fitness": np.round(ga_fit, 4).tolist()},
        "cycling": {"gradient_pct": np.round(grad, 2).tolist(), "difficulty_curve": np.round(grad_diff, 2).tolist(), "points_ranks": list(range(1, 16)), "flat_points": [50, 30, 20, 18, 16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2], "mountain_points": [20, 17, 15, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]},
    }


@router.post("/ga/run")
def run_ga(req: GAReq):
    stages = engine.read_parquet("stages")
    sres = engine.read_parquet("stage_results")
    if not req.stream:
        return run_peloton_ga(stages, sres, population_size=req.population_size, generations=req.generations, mutation_rate=req.mutation_rate, seed=req.seed)

    def _sse():
        evs = []
        res = run_peloton_ga(stages, sres, population_size=req.population_size, generations=req.generations, mutation_rate=req.mutation_rate, seed=req.seed, on_generation=lambda r: evs.append(f"event: generation\ndata: {json.dumps(r)}\n\n"))
        for e in evs:
            yield e
        yield f"event: complete\ndata: {json.dumps(res)}\n\n"

    return StreamingResponse(_sse(), media_type="text/event-stream")


@router.get("/clusters")
def clusters(era_min: int = 1903, era_max: int = 2026):
    res = dict(runtime.clusters)
    if res.get("points"):
        res["points"] = [p for p in res["points"] if p.get("last_year", 2026) >= era_min and p.get("first_year", 1903) <= era_max]
    return res


@router.get("/datasets")
def datasets():
    return engine.query_sqlite("SELECT * FROM mat_provenance ORDER BY ingested_at DESC")


@router.post("/datasets/upload")
async def upload_chunk(file: UploadFile = File(...), dataset_id: Optional[str] = Form(None), chunk_index: int = Form(0), total_chunks: int = Form(1)):
    return jobs.receive_chunk(dataset_id, file.filename or "upload.csv", chunk_index, total_chunks, await file.read())


@router.post("/datasets/{dataset_id}/map")
def map_cols(dataset_id: str, mapping: dict[str, str] = Body(...)):
    try:
        return jobs.set_mapping(dataset_id, mapping)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/datasets/{dataset_id}/ingest")
def ingest_ds(dataset_id: str, req: IngestReq):
    try:
        return jobs.start_ingest(dataset_id, req.dataset_name, req.license_name, req.chunk_size, on_complete=engine.cache.clear)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/jobs/{job_id}")
def job_status(job_id: str):
    j = jobs.get_job(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found")
    return j


@router.post("/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    j = jobs.cancel_job(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found")
    return j


@router.get("/datasets/{dataset_id}/quality")
def dataset_quality(dataset_id: str):
    q = jobs.get_quality(dataset_id)
    if not q:
        raise HTTPException(status_code=404, detail="Quality report not found")
    return q


app = FastAPI(title="Peloton: Tour de France Analytics & Soft Computing API", version="1.0.0", docs_url="/docs")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def val_err(_req: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "Validation failed", "details": exc.errors()})


app.include_router(router)


@app.get("/")
def index():
    p = FRONTEND_DIR / "index.html"
    return FileResponse(p) if p.exists() else JSONResponse({"message": "Peloton API running", "docs": "/docs"})


@app.get("/design.html")
def design():
    return FileResponse(FRONTEND_DIR / "design.html")


@app.get("/charts.html")
def charts():
    return FileResponse(FRONTEND_DIR / "charts.html")


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
