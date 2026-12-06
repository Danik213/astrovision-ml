import csv
import sqlite3
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:8000/predict"
N_NORMAL = 300
N_SHIFTED = 300

COLS = ["Star_ID", "Temperature_K", "Luminosity_L_Sun", "Radius_R_Sun", "Mass_M_Sun", "Distance_LY",
        "Apparent_Magnitude", "Absolute_Magnitude", "Age_Million_Years", "Metallicity",
        "Rotation_Speed_KM_S", "Surface_Gravity", "Spectral_Class", "Variable_Star",
        "Star_Color", "Constellation"]

conn = sqlite3.connect(BASE / "data" / "astrovision.db")
df = pd.read_sql(
    f"SELECT {', '.join(COLS)} FROM stars WHERE Star_ID IN (SELECT Star_ID FROM new_input_ids)", conn)
conn.close()

df = df.sample(frac=1, random_state=42).reset_index(drop=True)   # перемішуємо
if len(df) < N_NORMAL + N_SHIFTED:
    raise SystemExit("У new_input замало об'єктів. Спочатку виконайте POST /train-model.")

normal = df.iloc[:N_NORMAL].copy()
shifted = df.iloc[N_NORMAL:N_NORMAL + N_SHIFTED].copy()


shifted["Temperature_K"] *= 1.3
shifted["Luminosity_L_Sun"] *= 2.0
shifted["Radius_R_Sun"] *= 1.5
shifted["Mass_M_Sun"] *= 1.5

log_path = BASE / "monitoring" / "send_log.csv"
log_path.parent.mkdir(exist_ok=True)
is_new = not log_path.exists()


def send(rows, scenario, writer, session):
    for i, rec in enumerate(rows.to_dict("records"), start=1):
        r = session.post(URL, json=rec, timeout=60)
        if r.status_code != 200:
            raise SystemExit(f"Помилка {r.status_code}: {r.text}")
        body = r.json()
        writer.writerow([body["input_id"], body["prediction_id"], rec["Star_ID"], scenario])
        if i % 50 == 0:
            print(f"{scenario}: {i}/{len(rows)}")


with open(log_path, "a", newline="", encoding="utf-8") as f, requests.Session() as session:
    writer = csv.writer(f)
    if is_new:
        writer.writerow(["input_id", "prediction_id", "Star_ID", "scenario"])
    send(normal, "normal", writer, session)
    send(shifted, "shifted", writer, session)

print("Готово. Журнал запитів:", log_path)