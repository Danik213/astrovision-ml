import json
from datetime import datetime
from typing import Literal, Optional
import joblib
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator

from app.config import MODELS_DIR
from app.db import NUM, get_db, init_db

router = APIRouter()
COLS = ["Star_ID"] + NUM + ["Spectral_Class", "Variable_Star", "Star_Color", "Constellation"]


class StarInput(BaseModel):
    Star_ID: Optional[str] = None
    Temperature_K: Optional[float] = Field(None, gt=0)
    Luminosity_L_Sun: Optional[float] = Field(None, ge=0)
    Radius_R_Sun: Optional[float] = Field(None, gt=0)
    Mass_M_Sun: Optional[float] = Field(None, gt=0)
    Distance_LY: Optional[float] = Field(None, gt=0)
    Apparent_Magnitude: Optional[float] = None
    Absolute_Magnitude: Optional[float] = None
    Age_Million_Years: Optional[float] = Field(None, ge=0)
    Metallicity: Optional[float] = None
    Rotation_Speed_KM_S: Optional[float] = Field(None, ge=0)
    Surface_Gravity: Optional[float] = Field(None, gt=0)
    Spectral_Class: Optional[Literal["O", "B", "A", "F", "G", "K", "M"]] = None
    Variable_Star: Optional[Literal["Yes", "No"]] = None
    Star_Color: Optional[str] = None
    Constellation: Optional[str] = None

    @model_validator(mode="after")
    def not_empty(self):
        vals = [getattr(self, c) for c in COLS if c != "Star_ID"]
        missing = sum(v is None for v in vals)
        if missing == len(vals):
            raise ValueError("Порожній запит: не передано жодної ознаки")
        if missing > len(vals) / 2:
            raise ValueError("Забагато порожніх ознак для надійного передбачення")
        return self

    model_config = {"json_schema_extra": {"example": {
        "Star_ID": "NEW_0001", "Temperature_K": 4941.457, "Luminosity_L_Sun": 161.574,
        "Radius_R_Sun": 1.11, "Mass_M_Sun": 2.419, "Distance_LY": 70.259,
        "Apparent_Magnitude": 5.975, "Absolute_Magnitude": -0.691, "Age_Million_Years": 1969.922,
        "Metallicity": 0.06, "Rotation_Speed_KM_S": 2.54, "Surface_Gravity": 537.951,
        "Spectral_Class": "K", "Variable_Star": "No", "Star_Color": "Orange", "Constellation": "Lyra"}}}


@router.post("/predict")
def predict(payload: StarInput, conn=Depends(get_db)):
    try:
        model = joblib.load(MODELS_DIR / "random_forest.joblib")
        pre = joblib.load(MODELS_DIR / "preprocessor.joblib")
        meta = json.loads((MODELS_DIR / "meta.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(409, "Модель ще не навчена. Спочатку викличте POST /train-model")

    init_db(conn)
    rec = payload.model_dump()
    X = pre.transform(pd.DataFrame([rec]).reindex(columns=COLS))
    proba = model.predict_proba(X)[0]
    best = int(proba.argmax())
    y_pred = int(model.classes_[best])
    classes = meta["classes"]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cur = conn.execute(
        f"INSERT INTO inference_inputs ({', '.join(COLS)}, created_at) VALUES ({', '.join('?' * (len(COLS) + 1))})",
        [rec[c] for c in COLS] + [now])
    input_id = cur.lastrowid
    cur = conn.execute(
        "INSERT INTO predictions (Star_ID, input_id, model_name, source, y_pred, class_name, confidence, created_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (rec["Star_ID"], input_id, "random_forest", "inference", y_pred, classes[y_pred],
         round(float(proba[best]), 4), now))
    conn.commit()

    return {"prediction_id": cur.lastrowid, "input_id": input_id, "predicted_type_id": y_pred,
            "predicted_class": classes[y_pred], "confidence": round(float(proba[best]), 4),
            "model_version": meta["version"]}