import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

MODEL_PATH = "xgb_model_cuti.joblib"

MODEL_COLUMNS = [
    'TAHUN MASUK', 'LAMA BEKERJA', 'SURAT_DOKTER', 'IJIN_FULL', 'TERLAMBAT', 
    'CUTI', 'SISA_CUTI', 'HARI_KERJA', 'BULAN', 'TAHUN', 'DIVISI_CASHIER', 
    'DIVISI_DOCUMENT', 'DIVISI_MARKETING', 'DIVISI_OPERATIONAL', 
    'DIVISI_STORAGE', 'DIVISI_WAREHOUSE', 'JABATAN_Assistant Coordinator Ship FCL', 
    'JABATAN_Assistant Traffic Collector', 'JABATAN_Cargo Consultant', 
    'JABATAN_Coordinator Air', 'JABATAN_Coordinator LCL', 
    'JABATAN_Coordinator Packer', 'JABATAN_Coordinator Ship FCL', 
    'JABATAN_Document FCL', 'JABATAN_Document LCL & Cashier', 
    'JABATAN_Driver', 'JABATAN_Driver Box', 'JABATAN_Driver Engkel', 
    'JABATAN_Driver Fultura', 'JABATAN_Driver Pickup', 'JABATAN_Driver Traga', 
    'JABATAN_Driver Truck', 'JABATAN_Head Loader', 'JABATAN_Head of Warehouse', 
    'JABATAN_Kernet Traga', 'JABATAN_Messenger', 
    'JABATAN_Supervisor Cargo Consultant', 'JABATAN_Supervisor Document FCL', 
    'JABATAN_Traffic Collector', 'JABATAN_Warehouse Admin'
]

app = FastAPI(
    title="XGBoost Prediksi Cuti API",
    description="API untuk memprediksi jumlah cuti yang akan diambil karyawan pada bulan berikutnya.",
    version="1.0.0"
)

origins = [
    "http://localhost",
    "http://localhost:3000",
    "http://localhost:5173",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pemuatan Model ---
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model '{MODEL_PATH}' berhasil dimuat.")
except FileNotFoundError:
    model = None
    print(f"ERROR: File model '{MODEL_PATH}' tidak ditemukan.")
except Exception as e:
    model = None
    print(f"Terjadi error saat memuat model: {e}")


# --- Skema Data (Request Body) ---
class InputData(BaseModel):
    surat_dokter: int
    ijin_full: float
    terlambat: float
    cuti: float
    sisa_cuti: float
    hari_kerja: float
    bulan: int
    tahun_masuk: int
    lama_bekerja: int
    tahun: int
    divisi: str 
    jabatan: str

@app.get("/")
def read_root():
    return {"message": "Selamat datang di API Prediksi Jumlah Cuti"}

@app.post("/predict")
def predict_cuti(data: InputData):
    if model is None:
        raise HTTPException(status_code=500, detail="Model tidak tersedia untuk prediksi.")

    try:
        input_df = pd.DataFrame([data.dict()])
        
        # Mengubah nama kolom agar cocok dengan format one-hot encoding (UPPERCASE)
        input_df.columns = [col.upper().replace('_', ' ') for col in input_df.columns]

        # 2. Lakukan One-Hot Encoding pada fitur kategorikal
        input_encoded = pd.get_dummies(input_df)

        # 3. Rekonstruksi DataFrame agar cocok dengan data training
        final_df = input_encoded.reindex(columns=MODEL_COLUMNS, fill_value=0)

        prediction = model.predict(final_df.to_numpy())
        
        return {"prediksi_cuti_bulan_depan": round(float(prediction[0]), 2)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Terjadi error saat prediksi: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)