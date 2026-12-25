"""Loopback-only recognition and drawing review. Run with python -m demo.webui."""

import argparse
import csv
import hashlib
import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import infer
from .dataset import rows
from .device_expansion import EXPANDED_NAMES
from .labels import NAMES
from .r6_data import read_image
from .webui_package import BASE_MANIFESTS, export_package, learning_records, textbook_group
from .webui_review import (
    DEFERRED_CLASSES, UNREVIEWED, apply_actions, box_iou, export_dataset, initial_review, label_text, read_json,
    review_state, review_view, seeded_predictions, timestamp_actions, write_json,
)

DATA = Path("webui_data")
R6 = Path("data/original_labels/r6")
R8 = Path("data/original_labels/r8")
PROFILE = Path("runs/core_classes_r6/device_profile.json")
R7_PROFILE = Path("runs/core_classes_r7/device_profile.json")
STATIC = Path(__file__).with_name("webui_static")
Model = Literal["cli", "baseline", "r6", "r7"]
DEFAULT_MODEL = "r6"
FALLBACK_MODEL = "baseline"
EXPANDED_WEIGHTS = Path("runs/device_expansion/weights/best.pt")
BASELINE_CLASSES = {"baseline": EXPANDED_NAMES, "cli": NAMES}
MAX_UPLOAD = 100 * 1024 * 1024
LOGGER = logging.getLogger(__name__)


def default_model():
    """R6 is the page default; without its local profile the five-class baseline is used."""
    return DEFAULT_MODEL if PROFILE.is_file() else FALLBACK_MODEL


def profiles():
    """Device profiles of the profile-based models; R7 is opt-in until its evaluation decides otherwise."""
    return {"r6": PROFILE, "r7": R7_PROFILE}


def chosen_model(model):
    model = model or default_model()
    if model in profiles() and not profiles()[model].is_file():
        raise HTTPException(409, "所选模型在本机不可用。")
    return model
CLASS_NAMES_ZH = {
    "circuit_breaker": "断路器", "disconnector": "隔离开关", "transformer": "变压器",
    "generator": "发电机", "earthing_switch": "接地开关", "surge_arrester": "避雷器",
    "fuse": "熔断器", "current_transformer": "电流互感器", "voltage_transformer": "电压互感器",
    "reactor": "电抗器", "capacitor": "电容器", "motor": "电动机", "load_switch": "负荷开关",
    "earth": "接地符号", "resistor": "电阻器", "contactor": "接触器",
    "cable_termination": "电缆终端头", "outgoing_feeder_end": "出线端",
    "unknown": "无法确认",
}
PROGRESS_ZH = {
    "Reading source": "正在读取图纸",
    "Waiting for analysis": "等待解析",
    "Detecting devices": "正在识别设备",
    "Extracting lines and building topology": "正在提取线段并构建拓扑",
    "Writing analysis": "正在保存解析结果",
    "Analysis complete": "解析完成",
}
ERRORS_ZH = {
    "The confirmed final test PDF is sealed": "该图纸属于封存的最终测试集，不能打开。",
    "This drawing is sealed pending role confirmation": "该图纸已封存，等待用户确认验证或测试用途，不能打开。",
    infer.SEALED_ROLE_MESSAGES["external_val"]: "该图纸已封存为外部验证集（external_val），不能打开。",
    infer.SEALED_ROLE_MESSAGES["test_b"]: "该图纸已封存为 Test-B 测试集，不能打开。",
    infer.SEALED_ROLE_MESSAGES["test_s2"]: "该图纸已封存为 Test-S2 合成压力测试集，不能打开。",
    infer.SEAL_UNAVAILABLE: "本地清单缺少封存测试集登记，无法排除封存图纸，已拒绝。",
    "An image uses page 1, without a PDF clip or vector extraction": "图片只有第 1 页。",
    "Could not decode the source image": "无法读取图片，请检查文件格式或文件是否损坏。",
    "The local manifest has no reviewed plant P1 SHA-256": "本地清单缺少已核验的厂内 P1 图纸指纹。",
    "The authorized plant P1 source differs from the reviewed source": "厂内 P1 图纸与本地清单记录不符。",
    "Rendered page exceeds 45 MP. Use a region or lower DPI.": "页面超过 4500 万像素，请降低分辨率。",
    "No reliable orthogonal stroked paths in the requested region": "没有找到可靠的正交矢量线段。",
    "No reliable orthogonal or slanted stroked paths in the requested region": "没有找到可靠的正交或斜向矢量线段。",
    "The device profile weights differ from the recorded SHA-256": "模型权重与配置记录不符。",
    "The model's classes do not match the configured ID mapping": "模型类别与配置记录不符。",
}


def analysis_error(error):
    message = str(error)
    if message in ERRORS_ZH:
        return ERRORS_ZH[message]
    if isinstance(error, FileNotFoundError):
        return "找不到图纸、模型权重或所需的本地配置文件。"
    if isinstance(error, infer.pymupdf.FileDataError):
        return "无法读取 PDF，请检查文件是否损坏。"
    if isinstance(error, IndexError) and message.startswith("page "):
        return "页码超出图纸范围。"
    if message.startswith("Unexpected model classes:"):
        return "模型的类别与所选模型配置不符。"
    return "解析失败，请查看服务日志了解原因。"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def catalog():
    entries = {}
    for row in csv_rows(Path("data/symbol_catalog.csv")):
        key = row["class_name"]
        entry = entries.setdefault(key, {"en": key, "zh": CLASS_NAMES_ZH.get(key, "其他类别"),
                                         "references": []})
        if row["train"].strip().lower() == "yes" and row["symbol_id"]:
            reference = f'{row["standard"]} {row["symbol_id"]}'
            if reference not in entry["references"]:
                entry["references"].append(reference)
    entries.setdefault("unknown", {"en": "unknown", "zh": CLASS_NAMES_ZH["unknown"], "references": []})
    return {key: {**entry, "deferred": key in DEFERRED_CLASSES} for key, entry in entries.items()}


def r6_drawings():
    manifest = R6 / "manifest.json"
    return read_json(manifest)["drawings"] if manifest.is_file() else []


def pending_items():
    path = R6 / "pending_review.csv"
    if not path.is_file():
        return []
    items = []
    for i, row in enumerate(csv_rows(path)):
        candidates = [name.strip() for name in row["candidate_class"].split("|")]
        reasons = []
        if len(candidates) > 1:
            reasons.append("class_conflict")
        if DEFERRED_CLASSES.intersection(candidates):
            reasons.append("deferred_class_candidate")
        items.append({"id": i, **row, "candidate_classes": candidates, "queue_reasons": reasons})
    return items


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


def review_tasks():
    """Drawings that need a person before R8, joined with their registered image and existing labels."""
    path, registry = R8 / "review_tasks.csv", R8 / "registry.json"
    if not path.is_file() or not registry.is_file():
        return []
    data = read_json(registry)
    drawings = {row["drawing_id"]: row for row in data["drawings"]}
    tasks = []
    for row in csv_rows(path):
        drawing = drawings[row["drawing_id"]]
        labels = [(data["class_names"][c], *box) for c, *box in drawing["boxes"] or []]
        tasks.append({**row, "priority": int(row["priority"]), "classes": row["classes"].split("|"),
                      "family": drawing["family"], "role": drawing["role"], "labels": labels,
                      "image": drawing["image"], "image_sha256": drawing["image_sha256"]})
    return sorted(tasks, key=lambda task: task["priority"])


def source_group(digest, page, drawing=None):
    for entry in r6_drawings():
        if entry["image_sha256"] == digest:
            return entry["family"], entry["split"]
    base_drawings = [entry for manifest in BASE_MANIFESTS if manifest.is_file()
                     for entry in read_json(manifest)["drawings"]]
    for entry in base_drawings:
        if entry["source_sha256"] == digest and str(entry["page"]) == str(page):
            return entry["family"], "train" if entry["split"] == "train" else "holdout_internal"
    textbook = textbook_group(digest, page)
    if textbook:
        # Registered pages keep their own split, even when the family also has training pages.
        return textbook
    matches = [row for row in rows() if row["sha256"] == digest]
    if drawing is not None:
        exact = next((row for row in matches if row["drawing_id"] == drawing), None)
    else:
        exact = next((row for row in matches if row["page"] == str(page)), None)
    row = exact or {}
    return row.get("drawing_family") or row.get("document_group") or f"source:{digest}", row.get("split", "")


def pair_models(base, other):
    """Greedy same-class pairing at IoU 0.5; what is left is found by one model only."""
    remaining, both, only_other = list(base), 0, []
    for device in sorted(other, key=lambda item: -item["confidence"]):
        best = max((item for item in remaining if item["class"] == device["class"]),
                   key=lambda item: box_iou(item["bbox_px"], device["bbox_px"]), default=None)
        if best and box_iou(best["bbox_px"], device["bbox_px"]) >= 0.5:
            remaining.remove(best)
            both += 1
        else:
            only_other.append(device)
    keep = ("id", "class", "bbox_px", "confidence")
    return {"both": both, "only_base": [{k: item[k] for k in keep} for item in remaining],
            "only_other": [{k: item[k] for k in keep} for item in only_other]}


class Action(BaseModel):
    kind: Literal["add", "confirm", "change_class", "delete", "resize", "undo", "unresolved",
                  "ai_check", "approve", "reopen"]
    id: Annotated[str, Field(pattern=r"^[\w-]{1,80}$")] | None = None
    class_name: str | None = Field(default=None, alias="class")
    bbox_px: tuple[float, float, float, float] | None = None
    pending_id: int | None = None
    subtype: str | None = None


class SaveReview(BaseModel):
    revision: int = Field(ge=0)
    actions: list[Action]


class BatchConfirm(BaseModel):
    revision: int = Field(ge=0)
    class_name: str = Field(alias="class")
    min_confidence: float = Field(ge=0, le=1)
    actions: list[Action] = Field(default_factory=list)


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

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _error):
        return JSONResponse({"detail": "请求参数无效，请检查所填内容。"}, status_code=422)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.headers.get("host", "").split(":")[0] not in {"127.0.0.1", "localhost"}:
            return JSONResponse({"detail": "请通过本机地址访问。"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers['host']}":
            return JSONResponse({"detail": "不允许跨来源请求。"}, status_code=403)
        return await call_next(request)

    def update(folder, **values):
        with lock:
            path = folder / "job.json"
            write_json(path, {**(read_json(path) if path.exists() else {}), **values})

    def run(folder, model, source, page, dpi, kind, drawing, source_info, source_name):
        try:
            update(folder, status="running", progress=PROGRESS_ZH["Reading source"])
            output = folder / "analysis"
            args = argparse.Namespace(
                drawing=drawing if kind == "drawing" else None, pdf=source if kind == "pdf" else None,
                image=source if kind == "image" else None, plant_p1_development=kind == "plant",
                final=False, output=output,
                weights=EXPANDED_WEIGHTS if model == "baseline" else infer.DEFAULT_WEIGHTS,
                expected_class_names=BASELINE_CLASSES.get(model),
                device_profile=profiles().get(model),
                slanted=model in profiles(), r6_topology=model in profiles(),
                conf=0.25, page=page, dpi=dpi, clip=None, line_mode="auto", save_original=True,
                progress=lambda stage: update(folder, progress=PROGRESS_ZH.get(stage, "正在解析图纸")),
            )
            result = infer.infer(args)
            info = result["source"]
            family, split = source_group(info["sha256"], info["page"], drawing)
            if info.get("dataset_role") == "development_plant_p1" and not source_info:
                family, split = "development_plant_p1", "holdout_internal"
            if source_info:
                family, split = source_info["family"], source_info["split"]
            raster_hash = infer.sha256(output / "original.png")
            key = hashlib.sha256(f'{info["sha256"]}:{info["page"]}:{raster_hash}'.encode()).hexdigest()
            update(folder, status="done", progress=PROGRESS_ZH["Analysis complete"], review_key=key,
                   review_source={**info, "source_group": family, "split": split,
                                  "drawing_id": drawing or info["drawing_id"],
                                  **({"source_name": source_name} if source_name else {})})
        except Exception as error:
            LOGGER.exception("Analysis failed for job %s", folder.name)
            update(folder, status="failed", progress=analysis_error(error))
        finally:
            with lock:
                active.discard(folder.name)

    def allocate():
        folder = root / "jobs" / str(uuid4())
        folder.mkdir(parents=True)
        return folder

    def queue(folder, model, source=None, page=1, dpi=200, kind="image", drawing=None,
              source_info=None, pending_id=None, source_name=None):
        with lock:
            update(folder, status="queued", progress=PROGRESS_ZH["Waiting for analysis"], model=model,
                   pending_id=pending_id)
            active.add(folder.name)
            app.state.pool.submit(run, folder, model, source, page, dpi, kind, drawing, source_info,
                                  source_name)
        return {"id": folder.name}

    def get_job(job_id, ready=False):
        folder = root / "jobs" / str(job_id)
        with lock:
            path = folder / "job.json"
            if not path.is_file():
                raise HTTPException(404, "找不到解析任务。")
            job = read_json(path)
            if job["status"] in {"running", "queued"} and folder.name not in active:
                job.update(status="failed", progress="服务重启导致解析中断，请重新上传。")
            # Jobs saved by an earlier version may still contain English messages.
            progress = job["progress"]
            if progress.isascii():
                job["progress"] = PROGRESS_ZH.get(progress, ERRORS_ZH.get(progress, "请查看服务日志了解任务详情。"))
        if ready and job["status"] != "done":
            raise HTTPException(409, job["progress"])
        return folder, job

    def get_review(folder, job):
        path = root / "reviews" / f'{job["review_key"]}.json'
        if path.is_file():
            record = read_json(path)
            if job["review_source"].get("source_name"):
                record["source"]["source_name"] = job["review_source"]["source_name"]
            return path, record
        devices = read_json(folder / "analysis" / "topology.json")["devices"]
        if (folder / "labels.json").is_file():
            devices = seeded_predictions(read_json(folder / "labels.json"), devices, names)
        return path, initial_review(job["review_source"], devices, folder.name)

    def render_review(record):
        original = root / "jobs" / record["image_job"] / "analysis" / "topology.json"
        return review_view(record, read_json(original))

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/catalog")
    def metadata():
        profiled = {}
        for key, path in profiles().items():
            found = []
            if path.is_file():
                found, _ = infer.profile_detection(path, read_json(path)["classes"])
            profiled[key] = {"label": f"{key.upper()} · 实验", "classes": found, "available": path.is_file()}
        models = {
            "r6": profiled["r6"],
            "baseline": {"label": "五类基线（device_expansion）", "classes": BASELINE_CLASSES["baseline"]},
            "cli": {"label": "三类基线（命令行默认）", "classes": BASELINE_CLASSES["cli"]},
        }
        if profiled["r7"]["available"]:
            models = {"r6": profiled["r6"], "r7": profiled["r7"], **{k: v for k, v in models.items() if k != "r6"}}
        return {"classes": classes, "models": models, "default_model": default_model()}

    @app.post("/api/upload", status_code=202)
    def upload(file: UploadFile = File(), model: Model | None = Form(None),
               page: int = Form(1, ge=1), dpi: int = Form(200, ge=36, le=600),
               source_name: str = Form("", max_length=80)):
        model = chosen_model(model)
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".pdf", ".png", ".jpg", ".jpeg"}:
            raise HTTPException(400, "请选择 PDF、PNG 或 JPG 文件。")
        digest = hashlib.sha256()
        total = 0
        while chunk := file.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD:
                raise HTTPException(413, "文件超过 100 MiB，无法上传。")
            digest.update(chunk)
        try:
            infer.development_source_hash(digest=digest.hexdigest())
        except ValueError as error:
            raise HTTPException(403, analysis_error(error)) from error
        folder = allocate()
        source = folder / f"source{suffix}"
        file.file.seek(0)
        with source.open("wb") as target:
            shutil.copyfileobj(file.file, target)
        return queue(folder, model, source, page, dpi, "pdf" if suffix == ".pdf" else "image",
                     source_name=source_name.strip())

    @app.post("/api/plant-p1", status_code=202)
    def plant(model: Model | None = Form(None), dpi: int = Form(200, ge=36, le=600)):
        return queue(allocate(), chosen_model(model), dpi=dpi, kind="plant")

    @app.get("/api/pending")
    def pending():
        statuses = {}
        with lock:
            for path in (root / "reviews").glob("*.json"):
                statuses.update(read_json(path)["pending"])
        return [{**item, "status": statuses.get(str(item["id"]), "pending")} for item in pending_items()]

    @app.post("/api/pending/{item_id}", status_code=202)
    def open_pending(item_id: int, model: Model | None = Form(None)):
        item = next((item for item in pending_items() if item["id"] == item_id), None)
        if item is None:
            raise HTTPException(404, "找不到待确认条目。")
        try:
            source, info = pending_source(item["drawing_id"])
        except (OSError, ValueError) as error:
            raise HTTPException(404, "无法读取待确认条目的原图。") from error
        return queue(allocate(), chosen_model(model), source=source, drawing=item["drawing_id"],
                     source_info=info, pending_id=item_id)

    @app.get("/api/tasks")
    def tasks():
        reviews = {}
        with lock:
            for path in (root / "reviews").glob("*.json"):
                record = read_json(path)
                reviews[record["source"]["sha256"]] = record
        result = []
        for task in review_tasks():
            record = reviews.get(task["image_sha256"])
            status = UNREVIEWED if record is None else review_state(record)
            result.append({**{k: task[k] for k in ("drawing_id", "priority", "classes", "reason", "family", "role")},
                           "existing_labels": len(task["labels"]), "status": status})
        return result

    @app.post("/api/tasks/{drawing_id}", status_code=202)
    def open_task(drawing_id: str, model: Model | None = Form(None)):
        task = next((task for task in review_tasks() if task["drawing_id"] == drawing_id), None)
        if task is None:
            raise HTTPException(404, "找不到这条核对任务。")
        source = Path(task["image"])
        if not source.is_file() or infer.sha256(source) != task["image_sha256"]:
            raise HTTPException(409, "任务图纸不存在或已改动，请重新运行数据检查。")
        folder = allocate()
        write_json(folder / "labels.json", task["labels"])
        split = {"train": "train", "candidate_train": "train", "candidate_selection": "candidate_selection"}.get(
            task["role"], "holdout_internal")
        return queue(folder, chosen_model(model), source=source, drawing=drawing_id,
                     source_info={"family": task["family"], "split": split})

    @app.post("/api/jobs/{job_id}/compare")
    def compare(job_id: UUID, model: Literal["r6", "r7"] = Form()):
        """Run another profile on the same raster and pair its boxes with this job's model boxes."""
        folder, job = get_job(job_id, ready=True)
        if not profiles()[model].is_file():
            raise HTTPException(409, "本机没有这个模型。")
        cached = folder / f"compare-{model}.json"
        if not cached.is_file():
            def detect():
                weights, listed = infer.read_device_profile(profiles()[model])
                known, settings = infer.profile_detection(profiles()[model], listed)
                devices, _, _ = infer.detection(read_image(folder / "analysis" / "original.png"), weights, 0.25,
                                                expected_names=known, **settings)
                write_json(cached, devices)
            app.state.pool.submit(detect).result()
        return {"model": model, "base_model": job["model"],
                **pair_models(read_json(folder / "analysis" / "topology.json")["devices"], read_json(cached))}

    @app.get("/api/jobs/{job_id}")
    def status(job_id: UUID):
        _, job = get_job(job_id)
        return {key: job[key] for key in ("status", "progress", "model", "pending_id")}

    @app.get("/api/jobs/{job_id}/analysis")
    def analysis(job_id: UUID):
        folder, job = get_job(job_id, ready=True)
        with lock:
            _, record = get_review(folder, job)
        return {"topology": read_json(folder / "analysis" / "topology.json"), "review": render_review(record),
                "model": job["model"], "pending_id": job["pending_id"]}

    def save_review(job_id, edit, batch=False, *, human=False):
        folder, job = get_job(job_id, ready=True)
        with lock:
            path, record = get_review(folder, job)
            if edit.revision != record["revision"]:
                raise HTTPException(409, "核对记录已更新，请重新打开解析结果再保存。")
            actions = [action.model_dump(by_alias=True, exclude_none=True) for action in edit.actions]
            try:
                if batch:
                    if edit.class_name not in names or edit.class_name == "unknown":
                        raise ValueError("Invalid class for batch confirmation")
                    edited = apply_actions(record, actions, names) if actions else record
                    confirmed = [
                        box["id"] for box in edited["final_boxes"]
                        if box["class"] == edit.class_name and not box.get("review_status")
                        and box.get("confidence") is not None and box["confidence"] >= edit.min_confidence
                    ]
                    actions.extend({"kind": "confirm", "id": key} for key in confirmed)
                    if not actions:
                        return {"review": render_review(record), "confirmed_ids": []}
                updated = apply_actions(record, timestamp_actions(actions, job["pending_id"], job["model"]),
                                        names, human=human)
            except (KeyError, TypeError, ValueError) as error:
                raise HTTPException(422, "无法应用核对操作，请检查所选设备和标注框。") from error
            write_json(path, updated)
        view = render_review(updated)
        return {"review": view, "confirmed_ids": confirmed} if batch else view

    @app.put("/api/jobs/{job_id}/review")
    def save(job_id: UUID, edit: SaveReview):
        return save_review(job_id, edit)

    @app.put("/api/jobs/{job_id}/review/human-approval")
    def approve(job_id: UUID, edit: SaveReview, request: Request):
        if request.headers.get("sec-fetch-site") != "same-origin" or not request.headers.get("origin"):
            raise HTTPException(403, "请在核对页面确认人工审核。")
        return save_review(job_id, edit, human=True)

    @app.post("/api/jobs/{job_id}/batch-confirm")
    def batch_confirm(job_id: UUID, edit: BatchConfirm):
        return save_review(job_id, edit, batch=True)

    @app.post("/api/exports", status_code=201)
    def package():
        with lock:
            try:
                return export_package(root, classes)
            except ValueError as error:
                raise HTTPException(409, ERRORS_ZH.get(str(error), str(error))) from error

    @app.get("/api/learning-records")
    def learning():
        with lock:
            return learning_records(root)

    @app.get("/api/jobs/{job_id}/files/{name}")
    def files(job_id: UUID, name: Literal["original.png", "topology.png", "topology.json",
                                        "labels.txt", "label-classes.json"]):
        folder, job = get_job(job_id, ready=True)
        if name == "label-classes.json":
            return JSONResponse([{"id": index, **entry} for index, entry in enumerate(classes.values())],
                                headers={"Content-Disposition": 'attachment; filename="label-classes.json"'})
        if name == "labels.txt":
            with lock:
                path, record = get_review(folder, job)
                if not path.exists():
                    raise HTTPException(409, "请先保存核对记录，再导出标签。")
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
    commands.add_parser("export-package", help="Zip all saved reviews")
    args = parser.parse_args()
    if args.command == "export":
        classes = catalog()
        manifest = export_dataset(DATA, args.output, list(classes),
                                  class_names_zh={key: entry["zh"] for key, entry in classes.items()})
        print(f"Exported {len(manifest['drawings'])} reviewed images to {args.output}")
    elif args.command == "export-package":
        print(export_package(DATA, catalog())["path"])
    else:
        import uvicorn

        uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
