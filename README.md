# JobShield — Deteksi Lowongan Kerja Palsu (Frontend + Backend)

Frontend: HTML + Tailwind (CDN) · Backend: Flask · Model: Soft Voting (Logistic Regression + Random Forest + XGBoost)
pada fitur TF-IDF + metadata, dilatih pada EMSCAD (bahasa Inggris). Threshold keputusan: 0.4495 (dari `model/config.json`).

## Struktur
```
jobshield/
├── frontend/index.html          # 3 halaman: Cek Lowongan, Perbandingan Model, Tentang Proyek
└── backend/
    ├── app.py                   # API Flask + menyajikan frontend
    ├── requirements.txt         # versi library DIKUNCI sesuai model
    └── model/                   # dari tim model: preprocessor, lr, rf, xgb, config, jobshield_infer.py
```

## Menjalankan (WAJIB venv baru, Python 3.11+)
```bash
cd backend
# hapus folder venv lama jika ada (versi scikit-learn-nya berbeda)
python -m venv venv
venv\Scripts\activate            # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python app.py                    # buka http://127.0.0.1:8000
```

## API
| Method | Endpoint | Keterangan |
|---|---|---|
| POST | `/api/predict` | wajib: `title`, `description`; opsional: `company_profile, requirements, benefits, location, salary_range, employment_type, required_experience, required_education, industry, function, department, telecommuting, has_company_logo, has_questions` |
| GET | `/api/metrics` | metrik Soft Voting pada data uji EMSCAD |
| GET | `/api/health` | status server dan model |

## Catatan
- Versi library harus sama dengan saat model dilatih (scikit-learn 1.6.1, xgboost 3.4.1, dst.), jika tidak model gagal dimuat.
- Model dilatih pada teks bahasa Inggris, jadi lowongan berbahasa Indonesia kurang akurat.
- Halaman "Perbandingan Model": baris Soft Voting memakai metrik aktual; LR, RF, XGBoost masih angka sampel
  (minta tim model mengirim metrik per model untuk melengkapi).
- Hasil hanya alat bantu penyaringan, bukan keputusan final.
