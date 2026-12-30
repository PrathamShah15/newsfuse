"""HTTP service and web page. Start it with `newsfuse serve`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from . import __version__
from .pipeline import summarize

ASSETS = Path(__file__).parent / "assets"
MAX_CHARACTERS = 200_000
Article = Annotated[str, StringConstraints(max_length=50_000)]


class Request(BaseModel):
    documents: list[Article] = Field(min_length=1, max_length=30)
    words: int = Field(110, ge=20, le=500)


app = FastAPI(title="NewsFuse", version=__version__)


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(ASSETS / "index.html", media_type="text/html")


@app.get("/api/examples")
def examples() -> list[dict]:
    """Invented news stories for trying the service."""
    return json.loads((ASSETS / "examples.json").read_text(encoding="utf-8"))


@app.post("/api/summarize")
def post_summary(request: Request) -> dict:
    if sum(map(len, request.documents)) > MAX_CHARACTERS:
        raise HTTPException(413, f"the articles are longer than {MAX_CHARACTERS} characters together")
    if not any(ch.isalpha() for d in request.documents for ch in d):
        raise HTTPException(422, "the articles contain no text")
    return summarize(request.documents, request.words).as_dict()
