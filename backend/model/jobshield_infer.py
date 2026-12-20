"""JobShield - modul inferensi mandiri.
Contoh:
    from jobshield_infer import JobShield
    js = JobShield()                       # memuat model dari folder ini
    hasil = js.predict({"title": "...", "description": "...", "company_profile": "...", "requirements": "..."})
    print(hasil)
"""
import os, re, json, joblib
import numpy as np, pandas as pd, scipy.sparse as sp

CAT_META = ["country", "employment_type", "required_experience", "required_education"]
RAW_COLS = ["title", "company_profile", "description", "requirements", "benefits", "location", "department", "salary_range",
            "employment_type", "required_experience", "required_education", "industry", "function",
            "telecommuting", "has_company_logo", "has_questions"]

def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"#url_[a-z0-9]+#", " urltoken ", s)
    s = re.sub(r"#email_[a-z0-9]+#", " emailtoken ", s)
    s = re.sub(r"#phone_[a-z0-9]+#", " phonetoken ", s)
    s = re.sub(r"https?://\S+|www\.\S+", " urltoken ", s)
    s = re.sub(r"\S+@\S+", " emailtoken ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def meta_frame(raw):
    m = pd.DataFrame(index=raw.index)
    for c in ["telecommuting", "has_company_logo", "has_questions"]: m[c] = raw[c].astype(int)
    m["has_salary"] = raw["salary_range"].notna().astype(int)
    for c in ["company_profile", "requirements", "benefits", "department", "industry", "function",
              "employment_type", "required_experience", "required_education", "location"]:
        m["na_" + c] = raw[c].isna().astype(int)
    for c in ["title", "company_profile", "description", "requirements", "benefits"]:
        m["len_" + c] = np.log1p(raw[c].fillna("").str.len())
    d = raw["description"].fillna("")
    m["desc_has_url"] = d.str.contains("#URL_", regex=False).astype(int)
    m["desc_has_email"] = d.str.contains("#EMAIL_", regex=False).astype(int)
    m["desc_has_phone"] = d.str.contains("#PHONE_", regex=False).astype(int)
    m["upper_ratio"] = d.map(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1))
    m["excl"] = d.str.count("!")
    m["country"] = raw["location"].fillna("NA").str.split(",").str[0].str.strip().replace("", "NA")
    for c in CAT_META[1:]: m[c] = raw[c].fillna("NA")
    return m

class JobShield:
    def __init__(self, model_dir=None):
        d = model_dir or os.path.dirname(os.path.abspath(__file__))
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        pre = joblib.load(os.path.join(d, "preprocessor.joblib"))
        self.tfidf, self.meta_tf, self.fs = pre["tfidf"], pre["meta_tf"], pre["feature_set"]
        self.weights, self.threshold = self.cfg["weights"], float(self.cfg["threshold"])
        self.models = {}
        for a in self.cfg["members"]:
            if a == "xgb":
                import xgboost as xgb
                b = xgb.Booster(); b.load_model(os.path.join(d, "xgb.ubj")); self.models[a] = b
            else:
                self.models[a] = joblib.load(os.path.join(d, a + ".joblib"))

    def _raw(self, jobs):
        df = pd.DataFrame(jobs if isinstance(jobs, list) else [jobs])
        for c in RAW_COLS:
            if c not in df.columns: df[c] = 0 if c in ("telecommuting", "has_company_logo", "has_questions") else np.nan
        for c in ("telecommuting", "has_company_logo", "has_questions"): df[c] = df[c].fillna(0)
        return df.reset_index(drop=True)

    def _features(self, raw):
        txt = (raw["title"].fillna("").astype(str) + " . " + raw["company_profile"].fillna("").astype(str) + " . " +
               raw["description"].fillna("").astype(str) + " . " + raw["requirements"].fillna("").astype(str) + " . " +
               raw["benefits"].fillna("").astype(str)).map(clean_text)
        T = self.tfidf.transform(txt).tocsr()
        if self.fs == "text": return T.astype(np.float32)
        M = sp.csr_matrix(self.meta_tf.transform(meta_frame(raw)))
        return sp.hstack([T, M]).tocsr().astype(np.float32)

    def predict_proba(self, jobs, detail=False):
        X = self._features(self._raw(jobs)); per = {}
        for a, mdl in self.models.items():
            if a == "xgb":
                import xgboost as xgb
                per[a] = mdl.predict(xgb.DMatrix(X))
            else:
                per[a] = mdl.predict_proba(X)[:, 1]
        p = sum(self.weights[a] * per[a] for a in per) / sum(self.weights.values())
        return (p, per) if detail else p

    def predict(self, jobs):
        """Satu dict -> satu hasil; list of dict -> list hasil."""
        single = not isinstance(jobs, list)
        p, per = self.predict_proba(jobs, detail=True); out = []
        for i, pi in enumerate(p):
            fraud = bool(pi >= self.threshold)
            out.append(dict(label="Fraudulent" if fraud else "Legitimate", fraud_probability=float(pi),
                            risk_score=round(float(pi) * 100, 1),
                            risk_level="Tinggi" if fraud else ("Sedang" if pi >= self.threshold * 0.5 else "Rendah"),
                            threshold=self.threshold, per_model={a: float(per[a][i]) for a in per}))
        return out[0] if single else out
