from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import HTMLResponse

from app import monitoring
from app.config import REPORTS_DIR
from app.db import get_db

router = APIRouter(tags=["monitoring"])


@router.post("/monitor/refresh", summary="Перебудувати звіти Evidently за даними з БД")
def refresh(conn=Depends(get_db)):
    try:
        return monitoring.generate_reports(conn)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/monitor", response_class=HTMLResponse, summary="Сторінка зі звітами моніторингу")
def monitor():
    ready = [k for k in monitoring.REPORTS if (REPORTS_DIR / f"{k}.html").exists()]
    if not ready:
        raise HTTPException(status_code=404, detail="Звіти ще не створено. Спочатку викличте POST /monitor/refresh")
    items = "".join(
        f'<li><a href="/monitor/reports/{k}.html" target="_blank">{monitoring.REPORTS[k]}</a></li>'
        for k in ready)
    return ("<html><head><meta charset='utf-8'><title>Моніторинг моделі</title></head>"
            f"<body><h1>Моніторинг моделі</h1><ul>{items}</ul></body></html>")