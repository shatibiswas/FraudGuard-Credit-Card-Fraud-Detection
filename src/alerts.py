
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

def init_db(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                analyst_note TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.commit()

def create_alert(db_path, transaction_id, probability, risk_level, predicted_label):
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("""
            INSERT INTO alerts
            (transaction_id, fraud_probability, risk_level, predicted_label, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'Pending', ?, ?)
        """, (str(transaction_id), float(probability), risk_level, predicted_label, now, now))
        conn.commit()
        return cur.lastrowid

def get_alerts(db_path):
    with sqlite3.connect(db_path) as conn:
        import pandas as pd
        return pd.read_sql_query("SELECT * FROM alerts ORDER BY alert_id DESC", conn)

def update_alert(db_path, alert_id, status, note):
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            UPDATE alerts SET status=?, analyst_note=?, updated_at=? WHERE alert_id=?
        """, (status, note, now, int(alert_id)))
        conn.commit()
