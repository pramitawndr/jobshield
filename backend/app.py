"""JobShield API (Flask). Jalankan: python app.py  ->  http://127.0.0.1:8000"""
import json, os, sys
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")
FRONT = os.path.abspath(os.path.join(BASE, "..", "frontend"))
sys.path.insert(0, MODEL_DIR)
from jobshield_infer import JobShield  # modul inferensi dari tim model

app = Flask(__name__, static_folder=FRONT, static_url_path="")
CORS(app)
js = JobShield(MODEL_DIR)
CONFIG = json.load(open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8"))

# field yang diteruskan ke model (opsional selain title & description)
OPTIONAL = ["company_profile", "requirements", "benefits", "location", "salary_range", "employment_type",
            "required_experience", "required_education", "industry", "function", "department",
            "telecommuting", "has_company_logo", "has_questions"]

@app.get("/")
def index():
    return send_from_directory(FRONT, "index.html")

@app.get("/api/health")
def health():
    return jsonify(status="ok", model=CONFIG["name"], threshold=CONFIG["threshold"])

@app.get("/api/metrics")
def metrics():
    return jsonify(name=CONFIG["name"], threshold=CONFIG["threshold"], metrics=CONFIG["test_metrics_emscad"])

@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    title, desc = str(data.get("title", "")).strip(), str(data.get("description", "")).strip()
    if not title or not desc:
        return jsonify(error="Judul dan deskripsi pekerjaan wajib diisi."), 400
    job = {"title": title, "description": desc}
    for k in OPTIONAL:
        v = data.get(k)
        if v not in (None, ""):
            job[k] = v
    try:
        r = js.predict(job)
    except Exception as e:  # jangan bocorkan stacktrace ke klien
        app.logger.exception("prediksi gagal")
        return jsonify(error="Gagal memproses lowongan."), 500
    pm = {k: round(v * 100, 2) for k, v in r["per_model"].items()}
    avg = round(r["fraud_probability"] * 100, 2)
    return jsonify(
        isFraud=r["label"] == "Fraudulent", label=r["label"].upper(), score=f"{avg:.2f}",
        riskLevel=r["risk_level"], lr=pm["lr"], rf=pm["rf"], xgb=pm["xgb"],
        threshold=round(r["threshold"] * 100, 2),
        formula=f"({pm['lr']}% + {pm['rf']}% + {pm['xgb']}%) / 3 = {avg:.2f}%")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
