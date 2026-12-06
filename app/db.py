import sqlite3
from app.config import DB_PATH

NUM = ["Temperature_K", "Luminosity_L_Sun", "Radius_R_Sun", "Mass_M_Sun", "Distance_LY",
       "Apparent_Magnitude", "Absolute_Magnitude", "Age_Million_Years", "Metallicity",
       "Rotation_Speed_KM_S", "Surface_Gravity"]


def connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def get_db():
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def init_db(conn):
    row = conn.execute("SELECT sql FROM sqlite_master WHERE name='predictions'").fetchone()
    if row and "'inference'" not in row[0]:
        conn.execute("DROP TABLE IF EXISTS predictions_lab3")
        conn.execute("ALTER TABLE predictions RENAME TO predictions_lab3")

    num_cols = ", ".join(f"{c} REAL" for c in NUM)
    conn.executescript(f"""
    CREATE TABLE IF NOT EXISTS inference_inputs (
        input_id INTEGER PRIMARY KEY AUTOINCREMENT,
        Star_ID TEXT,
        {num_cols},
        Spectral_Class TEXT, Variable_Star TEXT, Star_Color TEXT, Constellation TEXT,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS predictions (
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        Star_ID TEXT,
        input_id INTEGER,
        model_name TEXT NOT NULL,
        source TEXT NOT NULL CHECK (source IN ('train', 'inference')),
        y_true INTEGER,
        y_pred INTEGER NOT NULL,
        class_name TEXT,
        confidence REAL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (input_id) REFERENCES inference_inputs(input_id)
    );
    """)

    cols = [r[1] for r in conn.execute("PRAGMA table_info(stars_prepared)")]
    if cols and "timestamp" not in cols:
        conn.execute("ALTER TABLE stars_prepared ADD COLUMN timestamp TIMESTAMP")
        conn.execute("UPDATE stars_prepared SET timestamp = "
                     "(SELECT timestamp FROM stars WHERE stars.Star_ID = stars_prepared.Star_ID)")
    conn.commit()