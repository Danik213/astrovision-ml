from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app import inference, monitor, training
from app.config import REPORTS_DIR
from app.db import connect, init_db

REPORTS_DIR.mkdir(parents=True, exist_ok=True)   # папка має існувати до mount

@asynccontextmanager
async def lifespan(app):
    conn = connect()
    init_db(conn)
    conn.close()
    yield
app = FastAPI(title="AstroVision: класифікація зір", lifespan=lifespan)
app.include_router(training.router)
app.include_router(inference.router)
app.include_router(monitor.router)
app.mount("/monitor/reports", StaticFiles(directory=REPORTS_DIR), name="monitor-reports")