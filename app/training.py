import json
from datetime import datetime

import joblib
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from app.config import MODELS_DIR
from app.db import get_db, init_db
from app.preprocessing import StarPreprocessor

router = APIRouter()

BEST_PARAMS = dict(n_estimators=200, max_depth=30, min_samples_split=2,
                   min_samples_leaf=3, max_features=0.5)   # з п. 11 лабораторної 3


@router.post("/train-model")
def train_model(conn=Depends(get_db)):
    init_db(conn)
    df = pd.read_sql_query(
        "SELECT s.*, t.Type_Name FROM stars s JOIN star_types t ON s.Type_ID = t.Type_ID", conn)
    if df.empty:
        raise HTTPException(400, "Таблиця stars порожня")

    classes = sorted(df["Type_Name"].unique())
    y = df["Type_Name"].map({c: i for i, c in enumerate(classes)})

    # 90:10 -> train та new_input
    train_df, new_df, y_train, y_new = train_test_split(
        df, y, test_size=0.10, stratify=y, random_state=42)

    pre = StarPreprocessor().fit(train_df)
    X_train, X_new = pre.transform(train_df), pre.transform(new_df)

    model = RandomForestClassifier(**BEST_PARAMS, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    version = "rf-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "random_forest.joblib")
    joblib.dump(pre, MODELS_DIR / "preprocessor.joblib")
    (MODELS_DIR / "meta.json").write_text(
        json.dumps({"version": version, "classes": classes}, ensure_ascii=False), encoding="utf-8")

    # запис поділу та передбачень на train (source='train')
    pd.DataFrame({"Star_ID": new_df["Star_ID"]}).to_sql("new_input_ids", conn, if_exists="replace", index=False)
    pred = model.predict(X_train)
    conf = model.predict_proba(X_train).max(axis=1)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("DELETE FROM predictions WHERE source = 'train'")
    conn.executemany(
        "INSERT INTO predictions (Star_ID, model_name, source, y_true, y_pred, class_name, confidence, created_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        [(sid, "random_forest", "train", int(t), int(p), classes[int(p)], round(float(c), 4), now)
         for sid, t, p, c in zip(train_df["Star_ID"], y_train, pred, conf)])
    conn.commit()

    new_pred = model.predict(X_new)
    return {
        "model_version": version,
        "rows_train": len(train_df), "rows_new_input": len(new_df),
        "train_f1_macro": round(f1_score(y_train, pred, average="macro"), 4),
        "new_input_accuracy": round(accuracy_score(y_new, new_pred), 4),
        "new_input_f1_macro": round(f1_score(y_new, new_pred, average="macro"), 4),
        "saved_files": ["models/random_forest.joblib", "models/preprocessor.joblib", "models/meta.json"],
        "train_predictions_logged": len(train_df),
    }