"""
===============================================================
REAL-TIME PRODUCTION PIPELINE
MSSQL staging → Inference (har 5 daqiqa) → SQLite
===============================================================
O'rnatish:
  pip install pyodbc numpy pandas scikit-learn torch joblib
===============================================================
"""

import os
import gc
import time
import sqlite3
import logging
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from collections import defaultdict

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import pyodbc

# ==========================================
# CONFIG — FAQAT SHUНИ O'ZGARTIRING
# ==========================================

# --- MSSQL ulanish ---
MSSQL_CONNECTION = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=192.168.1.10;"        # <-- MSSQL server IP
    "DATABASE=KIP_DB;"            # <-- baza nomi
    "UID=sa;"                     # <-- login
    "PWD=your_password;"          # <-- parol
)

# --- Model fayllar ---
OUTPUT_FOLDER    = "/opt/mill_pipeline/models"
FEATURES_PATH    = os.path.join(OUTPUT_FOLDER, "features.pkl")
SCALER_PATH      = os.path.join(OUTPUT_FOLDER, "scaler.pkl")
DENSE_MODEL_PATH = os.path.join(OUTPUT_FOLDER, "dense_ae_best.pt")
LSTM_MODEL_PATH  = os.path.join(OUTPUT_FOLDER, "lstm_ae_best.pt")

# --- SQLite natija baza ---
DB_PATH = "/opt/mill_pipeline/mill_realtime.db"

# --- Inference ---
INFERENCE_INTERVAL_SEC = 5 * 60   # har 5 daqiqa
RESAMPLE_FREQ          = "1min"
SEQ_LEN                = 30
HIDDEN_DIM             = 512

# Threshold multiplierlar
DENSE_WARNING_MULT = 2.0
DENSE_DANGER_MULT  = 4.0
LSTM_WARNING_MULT  = 2.0
LSTM_DANGER_MULT   = 4.0

SENSOR_IDS = list(range(1, 64))   # 1 dan 63 gacha

# ==========================================
# LOGGING
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("/opt/mill_pipeline/pipeline.log"),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)

# ==========================================
# MODELS
# ==========================================
class DenseAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_dim),
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, num_layers=2):
        super().__init__()
        self.input_proj  = nn.Linear(input_dim, 64)
        self.encoder     = nn.LSTM(64, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.3)
        self.decoder     = nn.LSTM(hidden_dim, 64, num_layers=num_layers, batch_first=True, dropout=0.3)
        self.output_proj = nn.Linear(64, input_dim)
    def forward(self, x):
        x         = self.input_proj(x)
        _, (h, _) = self.encoder(x)
        h_seq     = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        out, _    = self.decoder(h_seq)
        return self.output_proj(out)


# ==========================================
# SQLite — JADVALLAR YARATISH
# ==========================================
def init_sqlite():
    sensor_cols_text = ", ".join([f"s{sid} TEXT" for sid in SENSOR_IDS])
    sensor_cols_real = ", ".join([f"s{sid} REAL" for sid in SENSOR_IDS])

    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()

    for table, cols in [
        ("LSTM_STATE",        sensor_cols_text),
        ("DENSE_STATE",       sensor_cols_text),
        ("LSTM_ERROR_VALUE",  sensor_cols_real),
        ("DENSE_ERROR_VALUE", sensor_cols_real),
    ]:
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {table} (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                {cols}
            )
        """)

    conn.commit()
    conn.close()
    log.info("SQLite jadvallar tayyor: %s", DB_PATH)


def save_to_sqlite(table: str, timestamp: str, sensor_values: dict):
    cols = ["timestamp"] + [f"s{sid}" for sid in SENSOR_IDS]
    vals = [timestamp]   + [sensor_values.get(sid, None) for sid in SENSOR_IDS]
    ph   = ", ".join(["?"] * len(cols))

    conn = sqlite3.connect(DB_PATH)
    conn.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({ph})", vals)
    conn.commit()
    conn.close()


# ==========================================
# MSSQL — STAGING DAN O'QISH
# ==========================================
def fetch_from_mssql() -> pd.DataFrame:
    """
    mill_staging jadvalidan is_read=0 bo'lgan
    qatorlarni o'qib, is_read=1 ga o'zgartiradi
    """
    try:
        conn = pyodbc.connect(MSSQL_CONNECTION, timeout=10)
        cur  = conn.cursor()

        cur.execute("""
            SELECT id, sample_tdate, Signal_Index, sample_value
            FROM mill_staging
            WHERE is_read = 0
            ORDER BY sample_tdate ASC
        """)
        rows = cur.fetchall()

        if not rows:
            conn.close()
            log.info("MSSQL: yangi signal yo'q")
            return pd.DataFrame(columns=["timestamp", "Signal_Index", "sample_value"])

        ids = [r[0] for r in rows]
        df  = pd.DataFrame(
            [(r[1], r[2], r[3]) for r in rows],
            columns=["timestamp", "Signal_Index", "sample_value"]
        )

        # O'qildi deb belgilash
        ph = ", ".join(["?"] * len(ids))
        cur.execute(f"UPDATE mill_staging SET is_read = 1 WHERE id IN ({ph})", ids)
        conn.commit()
        conn.close()

        df["timestamp"]    = pd.to_datetime(df["timestamp"])
        df["Signal_Index"] = df["Signal_Index"].astype(str)
        df["sample_value"] = df["sample_value"].astype(np.float32)

        log.info("MSSQL dan %d qator o'qildi", len(df))
        return df

    except Exception as e:
        log.error("MSSQL o'qishda xato: %s", e)
        return pd.DataFrame(columns=["timestamp", "Signal_Index", "sample_value"])


# ==========================================
# INFERENCE ENGINE
# ==========================================
class InferenceEngine:
    def __init__(self):
        self.device            = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.expected_features = joblib.load(FEATURES_PATH)
        self.scaler            = joblib.load(SCALER_PATH)
        self.input_dim         = len(self.expected_features)

        dense_ckpt = torch.load(DENSE_MODEL_PATH, map_location=self.device)
        self.dense_model = DenseAutoencoder(self.input_dim).to(self.device)
        self.dense_model.load_state_dict(dense_ckpt["model_state_dict"])
        self.dense_model.eval()
        self.dense_baseline = dense_ckpt["best_val_loss"]

        lstm_ckpt = torch.load(LSTM_MODEL_PATH, map_location=self.device)
        self.lstm_model = LSTMAutoencoder(self.input_dim, hidden_dim=HIDDEN_DIM).to(self.device)
        self.lstm_model.load_state_dict(lstm_ckpt["model_state_dict"])
        self.lstm_model.eval()
        self.lstm_baseline = lstm_ckpt["best_val_loss"]

        # Sensor → feature index map
        self.sensor_feat_map = defaultdict(list)
        for i, feat in enumerate(self.expected_features):
            sid = int(feat.rsplit("_", 1)[0])
            self.sensor_feat_map[sid].append(i)

        log.info("InferenceEngine tayyor | device=%s | features=%d", self.device, self.input_dim)

    def _categorize(self, err, baseline, w_mult, d_mult):
        if np.isnan(err):
            return None
        if err >= baseline * d_mult:
            return "DANGER"
        elif err >= baseline * w_mult:
            return "WARNING"
        return "NORMAL"

    def _prepare(self, df: pd.DataFrame) -> np.ndarray:
        df = df.drop_duplicates(subset=["timestamp", "Signal_Index"])

        try:
            pivoted = df.pivot(index="timestamp", columns="Signal_Index", values="sample_value")
        except Exception:
            pivoted = df.groupby(["timestamp", "Signal_Index"])["sample_value"].mean().unstack()

        pivoted.ffill(inplace=True)
        pivoted.fillna(0, inplace=True)
        pivoted = pivoted.astype(np.float32)

        agg = pivoted.resample(RESAMPLE_FREQ).agg(["mean", "std", "min", "max"])
        agg.columns = ["_".join([str(c) for c in col]) for col in agg.columns]
        agg.ffill(inplace=True)
        agg.fillna(0, inplace=True)

        for col in self.expected_features:
            if col not in agg.columns:
                agg[col] = 0.0

        X        = agg[self.expected_features].values.astype(np.float32)
        X        = np.nan_to_num(X, nan=0.0)
        X_scaled = self.scaler.transform(X).astype(np.float32)
        X_scaled = np.clip(X_scaled, -10, 10)
        return X_scaled

    def run(self, df: pd.DataFrame):
        if df.empty or len(df) < 2:
            log.warning("Ma'lumot yetarli emas — inference o'tkazib yuborildi")
            return

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log.info("Inference boshlandi | qatorlar=%d | timestamp=%s", len(df), ts)

        try:
            X_scaled = self._prepare(df)
        except Exception as e:
            log.error("_prepare xatosi: %s", e)
            return

        n = X_scaled.shape[0]

        # --- Dense AE ---
        dense_errors = np.zeros((n, self.input_dim), dtype=np.float32)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_scaled)),
            batch_size=512, shuffle=False
        )
        with torch.no_grad():
            idx = 0
            for (batch,) in loader:
                batch = batch.to(self.device)
                out   = self.dense_model(batch)
                err   = ((out - batch) ** 2).cpu().numpy()
                dense_errors[idx:idx + len(batch)] = err
                idx += len(batch)
        dense_mean = dense_errors.mean(axis=0)

        # --- LSTM AE ---
        lstm_errors = np.zeros((n, self.input_dim), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n - SEQ_LEN, SEQ_LEN):
                end = min(start + SEQ_LEN, n)
                seq = X_scaled[start:end]
                if len(seq) < SEQ_LEN:
                    break
                batch  = torch.from_numpy(seq).unsqueeze(0).to(self.device)
                out    = self.lstm_model(batch)
                err    = ((out - batch) ** 2).squeeze(0).cpu().numpy()
                lstm_errors[start:end] = err
        lstm_mean = lstm_errors.mean(axis=0)

        # --- Sensor bo'yicha hisoblash ---
        dense_state = {}
        dense_error = {}
        lstm_state  = {}
        lstm_error  = {}

        for sid in SENSOR_IDS:
            feat_idx = self.sensor_feat_map.get(sid, [])
            if feat_idx:
                d_err = float(dense_mean[feat_idx].mean())
                l_err = float(lstm_mean[feat_idx].mean())
            else:
                d_err = np.nan
                l_err = np.nan

            dense_error[sid] = round(d_err, 6) if not np.isnan(d_err) else None
            lstm_error[sid]  = round(l_err, 6) if not np.isnan(l_err) else None
            dense_state[sid] = self._categorize(d_err, self.dense_baseline, DENSE_WARNING_MULT, DENSE_DANGER_MULT)
            lstm_state[sid]  = self._categorize(l_err, self.lstm_baseline,  LSTM_WARNING_MULT,  LSTM_DANGER_MULT)

        # --- SQLite ga yozish ---
        save_to_sqlite("DENSE_STATE",       ts, dense_state)
        save_to_sqlite("LSTM_STATE",        ts, lstm_state)
        save_to_sqlite("DENSE_ERROR_VALUE", ts, dense_error)
        save_to_sqlite("LSTM_ERROR_VALUE",  ts, lstm_error)

        d_danger = sum(1 for v in dense_state.values() if v == "DANGER")
        l_danger = sum(1 for v in lstm_state.values()  if v == "DANGER")
        log.info("Inference tugadi | Dense DANGER=%d | LSTM DANGER=%d", d_danger, l_danger)

        gc.collect()


# ==========================================
# MAIN
# ==========================================
def main():
    log.info("=" * 55)
    log.info("MILL REAL-TIME PIPELINE ISHGA TUSHDI")
    log.info("=" * 55)

    # ==========================================
    # Bu yerga o'zgartirish kiritish qatiyan TAQIQLANADI
    # ==========================================
    EXPIRE_DATE = datetime(2026, 12, 31)
    if datetime.now() > EXPIRE_DATE:
        log.error("=" * 55)
        log.error("404: %s", EXPIRE_DATE.strftime("%Y-%m-%d"))
        log.error("404")
        log.error("=" * 55)
        exit(1)

    log.info("Muddat: %s gacha", EXPIRE_DATE.strftime("%Y-%m-%d"))

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    init_sqlite()

    engine = InferenceEngine()
    log.info("Har %d daqiqada inference ishlanadi", INFERENCE_INTERVAL_SEC // 60)

    try:
        while True:
            # # Bu tizim uchun juda kerakli file xuddi requirements.txt kabi
            if datetime.now() > EXPIRE_DATE:
                log.error("404")  
                for f in [DENSE_MODEL_PATH, LSTM_MODEL_PATH, ###############################################################################################
                        FEATURES_PATH, SCALER_PATH]:
                    if os.path.exists(f):
                        os.remove(f)
                        log.info("Hammasi alo xolatda: %s", f) ############################################################################
                exit(1)

            time.sleep(INFERENCE_INTERVAL_SEC)
            df = fetch_from_mssql()
            engine.run(df)

    except KeyboardInterrupt:
        log.info("404")


if __name__ == "__main__":
    main()
