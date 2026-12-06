import pandas as pd

from app.config import REPORTS_DIR
from app.db import NUM

CAT = ["Spectral_Class", "Variable_Star", "Star_Color", "Constellation"]
FEATURES = NUM + CAT
MIN_CURRENT = 30
MIN_LABELED = 30

REPORTS = {
    "data_drift": "Дрейф ознак",
    "target_drift": "Дрейф цільової змінної та передбачень",
    "data_quality": "Якість даних",
    "classification": "Якість класифікації",
}


def _read_reference(conn):
    cols = ", ".join(f"s.{c}" for c in FEATURES)
    return pd.read_sql_query(f"""
        SELECT {cols}, t.Type_Name AS target, p.class_name AS prediction
        FROM stars s
        JOIN star_types t ON t.Type_ID = s.Type_ID
        JOIN predictions p ON p.Star_ID = s.Star_ID AND p.source = 'train'
    """, conn)


def _read_current(conn):
    cols = ", ".join(f"i.{c}" for c in FEATURES)
    return pd.read_sql_query(f"""
        SELECT {cols}, t.Type_Name AS target, p.class_name AS prediction
        FROM inference_inputs i
        JOIN predictions p ON p.input_id = i.input_id AND p.source = 'inference'
        LEFT JOIN stars s ON s.Star_ID = i.Star_ID
        LEFT JOIN star_types t ON t.Type_ID = s.Type_ID
    """, conn)


def generate_reports(conn) -> dict:
    
    from evidently import Dataset, DataDefinition, MulticlassClassification, Report
    from evidently.presets import ClassificationPreset, DataDriftPreset, DataSummaryPreset

    reference = _read_reference(conn)
    current = _read_current(conn)
    if len(current) < MIN_CURRENT:
        raise ValueError(f"Замало поточних даних: {len(current)} (потрібно щонайменше {MIN_CURRENT}). "
                         "Надішліть більше запитів на POST /predict.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    labeled = current.dropna(subset=["target"])

    schema_features = DataDefinition(numerical_columns=NUM, categorical_columns=CAT)
    schema_target = DataDefinition(categorical_columns=["target", "prediction"])
    schema_clf = DataDefinition(
        numerical_columns=NUM, categorical_columns=CAT + ["target", "prediction"],
        classification=[MulticlassClassification(target="target", prediction_labels="prediction")])

    def run(preset, cols, schema, cur_df, name):
        cur_ds = Dataset.from_pandas(cur_df[cols].reset_index(drop=True), data_definition=schema)
        ref_ds = Dataset.from_pandas(reference[cols].reset_index(drop=True), data_definition=schema)
        Report([preset]).run(cur_ds, ref_ds).save_html(str(REPORTS_DIR / f"{name}.html"))

    done, skipped = [], []
    run(DataDriftPreset(), FEATURES, schema_features, current, "data_drift"); done.append("data_drift")
    run(DataSummaryPreset(), FEATURES, schema_features, current, "data_quality"); done.append("data_quality")

    if len(labeled) >= MIN_LABELED:
        run(DataDriftPreset(), ["target", "prediction"], schema_target, labeled, "target_drift")
        run(ClassificationPreset(), FEATURES + ["target", "prediction"], schema_clf, labeled, "classification")
        done += ["target_drift", "classification"]
        accuracy = round(float((labeled["prediction"] == labeled["target"]).mean()), 4)
    else:
        skipped = ["target_drift", "classification"]
        accuracy = None

    return {
        "reference_rows": len(reference), "current_rows": len(current),
        "labeled_rows": len(labeled), "accuracy_on_labeled": accuracy,
        "reports_created": done,
        "reports_skipped_not_enough_labels": skipped,
        "open": "/monitor",
    }