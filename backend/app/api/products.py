from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.vision.detector import is_open_vocabulary, normalize_prompt, prompt_error

router = APIRouter()
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def checked_product(settings, name: str, category: str) -> tuple[str, str]:
    """(name, description) for a new product, normalized; HTTP 400 if unusable."""
    category = normalize_prompt(category)
    if err := prompt_error(category):
        raise HTTPException(400, err)
    if not is_open_vocabulary(settings.detector.weights) and category not in settings.detector.base_vocabulary:
        raise HTTPException(400, f"this detector only knows {settings.detector.base_vocabulary}")
    if not name.strip():
        raise HTTPException(400, "name is required")
    return name.strip(), category


def _save_uploads(catalog, pid: str, files: list[UploadFile]) -> list[str]:
    ids = []
    d = catalog.image_dir(pid)
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in IMAGE_EXT:
            raise HTTPException(400, f"unsupported image type: {f.filename}")
        img_id = uuid.uuid4().hex[:10]
        path = d / f"{img_id}{ext}"
        with open(path, "wb") as out:
            shutil.copyfileobj(f.file, out)
        catalog.db.upsert_image(img_id, pid, str(path), None, None, "processing")
        ids.append(img_id)
    return ids


def _enroll_all(catalog, pid: str, ids: list[str]) -> None:
    for img_id in ids:
        catalog.enroll_image(pid, img_id)


@router.get("/meta")
def meta(request: Request):
    s = request.app.state.settings
    return {"suggestions": s.detector.base_vocabulary, "open_vocabulary": is_open_vocabulary(s.detector.weights),
            "category_groups": s.detector.category_groups,
            "thresholds": s.model_dump(include={"matching", "tracking", "events", "quality"}),
            "note": "All thresholds are uncalibrated prototype defaults."}


@router.post("/products")
def create_product(request: Request, background: BackgroundTasks, name: str = Form(...),
                   category: str = Form(...), files: list[UploadFile] = File(...)):
    st = request.app.state
    name, category = checked_product(st.settings, name, category)
    pid = st.catalog.create_product(name, category)
    ids = _save_uploads(st.catalog, pid, files)
    # Enrollment runs the detector + encoder: keep it out of the request handler.
    background.add_task(_enroll_all, st.catalog, pid, ids)
    return st.db.product(pid)


@router.get("/products")
def list_products(request: Request):
    return request.app.state.db.products()


@router.get("/products/{pid}")
def get_product(request: Request, pid: str):
    p = request.app.state.db.product(pid)
    if not p:
        raise HTTPException(404)
    return p


@router.delete("/products/{pid}")
def delete_product(request: Request, pid: str):
    st = request.app.state
    if not st.db.product(pid):
        raise HTTPException(404)
    st.db.execute("DELETE FROM products WHERE id=?", (pid,))
    shutil.rmtree(st.catalog.root / pid, ignore_errors=True)
    st.catalog.sync_vocabulary()
    return {"deleted": pid}


@router.post("/products/{pid}/images")
def add_images(request: Request, background: BackgroundTasks, pid: str, files: list[UploadFile] = File(...)):
    st = request.app.state
    if not st.db.product(pid):
        raise HTTPException(404)
    ids = _save_uploads(st.catalog, pid, files)
    background.add_task(_enroll_all, st.catalog, pid, ids)
    return st.db.product(pid)


@router.delete("/products/{pid}/images/{img_id}")
def delete_image(request: Request, pid: str, img_id: str):
    st = request.app.state
    st.db.execute("DELETE FROM product_images WHERE id=? AND product_id=?", (img_id, pid))
    return st.db.product(pid)


class CropBody(BaseModel):
    box: list[float]


@router.put("/products/{pid}/images/{img_id}/crop")
def set_crop(request: Request, pid: str, img_id: str, body: CropBody):
    st = request.app.state
    if len(body.box) != 4 or not st.catalog.manual_crop(pid, img_id, body.box):
        raise HTTPException(400, "invalid crop box")
    return st.db.product(pid)


@router.get("/products/{pid}/images/{img_id}/{kind}")
def image_file(request: Request, pid: str, img_id: str, kind: str):
    p = request.app.state.db.product(pid)
    img = next((i for i in p["images"] if i["id"] == img_id), None) if p else None
    path = (img or {}).get("crop_path" if kind == "crop" else "original_path")
    if not path or not Path(path).exists():
        raise HTTPException(404)
    return FileResponse(path)
