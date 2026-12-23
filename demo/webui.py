"""Loopback-only recognition and drawing review. Run with python -m demo.webui."""

import argparse
import csv
import hashlib
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import infer
from .dataset import rows
from .device_expansion import EXPANDED_NAMES
from .labels import NAMES
from .webui_review import (
    apply_actions, export_dataset, initial_review, label_text, read_json, timestamp_actions, write_json,
)

DATA = Path("webui_data")
R6 = Path("data/original_labels/r6")
PROFILE = Path("runs/core_classes_r6/device_profile.json")
STATIC = Path(__file__).with_name("webui_static")
Model = Literal["cli", "baseline", "r6"]
DEFAULT_MODEL = "baseline"
EXPANDED_WEIGHTS = Path("runs/device_expansion/weights/best.pt")
MAX_UPLOAD = 100 * 1024 * 1024


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def catalog():
    entries = {}
    for row in csv_rows(Path("data/symbol_catalog.csv")):
        key = row["class_name"]
        entry = entries.setdefault(key, {"en": key, "zh": row["name"], "references": []})
        if row["symbol_id"]:
            reference = f'{row["standard"]} {row["symbol_id"]}'
            if reference not in entry["references"]:
                entry["references"].append(reference)
    entries.setdefault("unknown", {"en": "unknown", "zh": "未知", "references": []})
    return entries


def r6_drawings():
    manifest = R6 / "manifest.json"
    return read_json(manifest)["drawings"] if manifest.is_file() else []


def pending_items():
    path = R6 / "pending_review.csv"
    return [{"id": i, **row} for i, row in enumerate(csv_rows(path))] if path.is_file() else []


def pending_source(drawing_id):
    for drawing in r6_drawings():
        if drawing["drawing_id"] == drawing_id:
            return R6 / drawing["image"], drawing
    # Pending-only crops without labels have no drawing entry in the R6 manifest.
    from .r6_data import candidate_path

    for row in csv_rows(R6 / "source_groups.csv"):
        if row["drawing_id"] == drawing_id and row["disposition"] in {"train_candidate", "holdout_internal"}:
            return candidate_path(row), {"drawing_id": drawing_id, "family": row["family"],
                                         "split": row["disposition"]}
    raise ValueError("Pending drawing has no registered source")


def source_group(digest, page, drawing=None):
    for entry in r6_drawings():
        if entry["image_sha256"] == digest:
            return entry["family"], entry["split"]
    matches = [row for row in rows() if row["sha256"] == digest]
    if drawing is not None:
        exact = next((row for row in matches if row["drawing_id"] == drawing), None)
    else:
        exact = next((row for row in matches if row["page"] == str(page)), None)
    row = exact or next(iter(matches), {})
    return row.get("document_group") or f"source:{digest}", row.get("split", "")


class Action(BaseModel):
    kind: Literal["add", "confirm", "change_class", "delete", "undo", "unresolved"]
    id: Annotated[str, Field(pattern=r"^[\w-]{1,80}$")] | None = None
    class_name: str | None = Field(default=None, alias="class")
    bbox_px: tuple[float, float, float, float] | None = None
    pending_id: int | None = None


class SaveReview(BaseModel):
    revision: int = Field(ge=0)
    actions: list[Action]


def create_app(root=DATA):
    classes = catalog()
    names = list(classes)
    active = set()
    lock = threading.RLock()

    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="recognition") as pool:
            app.state.pool = pool
            yield

    app = FastAPI(lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.headers.get("host", "").split(":")[0] not in {"127.0.0.1", "localhost"}:
            return JSONResponse({"detail": "Use the local loopback URL"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers['host']}":
            return JSONResponse({"detail": "Cross-origin requests are disabled"}, status_code=403)
        return await call_next(request)

    def update(folder, **values):
        with lock:
            path = folder / "job.json"
            write_json(path, {**(read_json(path) if path.exists() else {}), **values})

    def run(folder, model, source, page, dpi, kind, drawing, source_info):
        try:
            update(folder, status="running", progress="Reading source")
            output = folder / "analysis"
            args = argparse.Namespace(
                drawing=drawing if kind == "drawing" else None, pdf=source if kind == "pdf" else None,
                image=source if kind == "image" else None, plant_p1_development=kind == "plant",
                final=False, output=output,
                weights=EXPANDED_WEIGHTS if model == "baseline" else infer.DEFAULT_WEIGHTS,
                device_profile=PROFILE if model == "r6" else None,
                slanted=model == "r6", r6_topology=model == "r6",
                conf=0.25, page=page, dpi=dpi, clip=None, line_mode="auto", save_original=True,
                progress=lambda stage: update(folder, progress=stage),
            )
            result = infer.infer(args)
            info = result["source"]
            family, split = source_group(info["sha256"], info["page"], drawing)
            if source_info:
                family, split = source_info["family"], source_info["split"]
            raster_hash = infer.sha256(output / "original.png")
            key = hashlib.sha256(f'{info["sha256"]}:{info["page"]}:{raster_hash}'.encode()).hexdigest()
            update(folder, status="done", progress="Analysis complete", review_key=key,
                   review_source={**info, "source_group": family, "split": split,
                                  "drawing_id": drawing or info["drawing_id"]})
        except Exception as error:
            update(folder, status="failed", progress=str(error) or type(error).__name__)
        finally:
            with lock:
                active.discard(folder.name)

    def allocate():
        folder = root / "jobs" / str(uuid4())
        folder.mkdir(parents=True)
        return folder

    def queue(folder, model, source=None, page=1, dpi=200, kind="image", drawing=None,
              source_info=None, pending_id=None):
        with lock:
            update(folder, status="queued", progress="Waiting for analysis", model=model,
                   pending_id=pending_id)
            active.add(folder.name)
            app.state.pool.submit(run, folder, model, source, page, dpi, kind, drawing, source_info)
        return {"id": folder.name}

    def get_job(job_id, ready=False):
        folder = root / "jobs" / str(job_id)
        with lock:
            path = folder / "job.json"
            if not path.is_file():
                raise HTTPException(404, "Analysis not found")
            job = read_json(path)
            if job["status"] in {"running", "queued"} and folder.name not in active:
                job.update(status="failed", progress="Analysis was interrupted by a server restart")
        if ready and job["status"] != "done":
            raise HTTPException(409, job["progress"])
        return folder, job

    def get_review(folder, job):
        path = root / "reviews" / f'{job["review_key"]}.json'
        if path.is_file():
            return path, read_json(path)
        result = read_json(folder / "analysis" / "topology.json")
        return path, initial_review(job["review_source"], result["devices"], folder.name)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/catalog")
    def metadata():
        models = {
            "baseline": {"label": "五类基线 (device_expansion)", "classes": EXPANDED_NAMES},
            "cli": {"label": "Three-class CLI baseline", "classes": NAMES},
        }
        r6_classes = []
        if PROFILE.is_file():
            profile = read_json(PROFILE)
            r6_classes = [item["name"] for item in profile["classes"] if item.get("status") != "unlearned"]
        models["r6"] = {"label": "R6 · 实验", "classes": r6_classes, "available": PROFILE.is_file()}
        return {"classes": classes, "models": models, "default_model": DEFAULT_MODEL}

    @app.post("/api/upload", status_code=202)
    def upload(file: UploadFile = File(), model: Model = Form(DEFAULT_MODEL),
               page: int = Form(1, ge=1), dpi: int = Form(200, ge=36, le=600)):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".pdf", ".png", ".jpg", ".jpeg"}:
            raise HTTPException(400, "Choose a PDF, PNG or JPG")
        digest = hashlib.sha256()
        total = 0
        while chunk := file.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD:
                raise HTTPException(413, "Upload exceeds 100 MiB")
            digest.update(chunk)
        try:
            infer.development_source_hash(digest=digest.hexdigest())
        except ValueError as error:
            raise HTTPException(403, str(error)) from error
        folder = allocate()
        source = folder / f"source{suffix}"
        file.file.seek(0)
        with source.open("wb") as target:
            shutil.copyfileobj(file.file, target)
        return queue(folder, model, source, page, dpi, "pdf" if suffix == ".pdf" else "image")

    @app.post("/api/plant-p1", status_code=202)
    def plant(model: Model = Form(DEFAULT_MODEL), dpi: int = Form(200, ge=36, le=600)):
        return queue(allocate(), model, dpi=dpi, kind="plant")

    @app.get("/api/pending")
    def pending():
        statuses = {}
        with lock:
            for path in (root / "reviews").glob("*.json"):
                statuses.update(read_json(path)["pending"])
        return [{**item, "status": statuses.get(str(item["id"]), "pending")} for item in pending_items()]

    @app.post("/api/pending/{item_id}", status_code=202)
    def open_pending(item_id: int, model: Model = Form(DEFAULT_MODEL)):
        item = next((item for item in pending_items() if item["id"] == item_id), None)
        if item is None:
            raise HTTPException(404, "Pending item not found")
        try:
            source, info = pending_source(item["drawing_id"])
        except (OSError, ValueError) as error:
            raise HTTPException(404, "Pending drawing source unavailable") from error
        return queue(allocate(), model, source=source, drawing=item["drawing_id"],
                     source_info=info, pending_id=item_id)

    @app.get("/api/jobs/{job_id}")
    def status(job_id: UUID):
        _, job = get_job(job_id)
        return {key: job[key] for key in ("status", "progress", "model", "pending_id")}

    @app.get("/api/jobs/{job_id}/analysis")
    def analysis(job_id: UUID):
        folder, job = get_job(job_id, ready=True)
        with lock:
            _, record = get_review(folder, job)
        return {"topology": read_json(folder / "analysis" / "topology.json"), "review": record,
                "model": job["model"], "pending_id": job["pending_id"]}

    @app.put("/api/jobs/{job_id}/review")
    def save(job_id: UUID, edit: SaveReview):
        folder, job = get_job(job_id, ready=True)
        with lock:
            path, record = get_review(folder, job)
            if edit.revision != record["revision"]:
                raise HTTPException(409, "Review changed. Reopen the analysis before saving again.")
            actions = [action.model_dump(by_alias=True, exclude_none=True) for action in edit.actions]
            try:
                updated = apply_actions(record, timestamp_actions(actions, job["pending_id"]), names)
            except (KeyError, TypeError, ValueError) as error:
                raise HTTPException(422, f"Invalid review action ({error})") from error
            write_json(path, updated)
        return updated

    @app.get("/api/jobs/{job_id}/files/{name}")
    def files(job_id: UUID, name: Literal["original.png", "topology.png", "topology.json", "labels.txt"]):
        folder, job = get_job(job_id, ready=True)
        if name == "labels.txt":
            with lock:
                path, record = get_review(folder, job)
                if not path.exists():
                    raise HTTPException(409, "Save the review before exporting labels")
            return PlainTextResponse(label_text(record, names), headers={
                "Content-Disposition": 'attachment; filename="labels.txt"',
            })
        return FileResponse(folder / "analysis" / name, filename=None if name == "original.png" else name)

    return app


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    export = commands.add_parser("export", help="Export saved reviewed images and labels")
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        manifest = export_dataset(DATA, args.output, list(catalog()))
        print(f"Exported {len(manifest['drawings'])} reviewed images to {args.output}")
    else:
        import uvicorn

        uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
