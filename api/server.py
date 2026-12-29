"""HTTP API for the mobile app.

    PYTHONPATH=src .venv/bin/uvicorn api.server:app --host 0.0.0.0 --port 8000
"""
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api.service import MAX_COLD_SLOTS, MODELS, RecService, Request
from hmrec.config import IMAGE_DIR
from hmrec.data.io import image_path

MAX_CUSTOMERS = 300
app = FastAPI(title="Tarza duyarlı moda önerisi")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["*"])


@lru_cache(maxsize=1)
def service() -> RecService:
    return RecService.load()


class RecommendBody(BaseModel):
    user: int = Field(ge=0)
    model: str = "best"
    cold_slots: int = Field(1, ge=0, le=MAX_COLD_SLOTS)
    liked: list[int] = Field(default_factory=list, max_length=200)
    disliked: list[int] = Field(default_factory=list, max_length=200)


@app.get("/models")
def models() -> dict:
    return MODELS


@app.get("/customers")
def customers(limit: int = 50, only_new: bool = False) -> list[dict]:
    return service().customers(min(max(limit, 1), MAX_CUSTOMERS), only_new)


@app.get("/customers/{user}/history")
def history(user: int) -> list[dict]:
    svc = service()
    if not 0 <= user < len(svc.split.users):
        raise HTTPException(404, "müşteri bulunamadı")
    return [svc.item(i) for i in svc.history(user)[:12]]


@app.post("/recommend")
def recommend(body: RecommendBody) -> dict:
    try:
        return service().recommend(Request(body.user, body.model, body.cold_slots,
                                           tuple(body.liked), tuple(body.disliked)))
    except ValueError as err:
        raise HTTPException(400, str(err)) from err


@app.get("/images/{article_id}.jpg")
def image(article_id: int) -> FileResponse:
    path = image_path(IMAGE_DIR, article_id)
    if not path.exists():
        raise HTTPException(404, "fotoğraf yok")
    return FileResponse(path, media_type="image/jpeg")
