import os
import joblib
import numpy as np
from typing import Optional
from dotenv import load_dotenv
from services.preprocess import clean_resume_text, compute_keyword_overlap

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# ── Gemini / LangChain imports (graceful fallback) ────────────
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate
    from pydantic import BaseModel as PydanticBaseModel, field_validator
    from typing import List
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

# ── Gemini API Key (set GOOGLE_API_KEY in .env) ────────────────
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")

# ── ML Model registry ─────────────────────────────────────────
ML_MODELS = {
    "logistic_regression": {
        "model":      "model_lr.pkl",
        "vectorizer": "vectorizer_lr.pkl",
        "encoder":    "label_encoder.pkl",
        "name":       "TF-IDF + Logistic Regression",
    },
    "random_forest": {
        "model":      "model_rf.pkl",
        "vectorizer": "vectorizer_rf.pkl",
        "encoder":    "label_encoder.pkl",
        "name":       "TF-IDF + Random Forest",
    },
}

# ── Category → expected skills map (from original notebook) ───
CATEGORY_SKILLS = {
    "Data Science":         ["python", "pandas", "numpy", "machine learning", "scikit-learn"],
    "Web Developer":        ["html", "css", "javascript", "react", "typescript"],
    "Software Engineer":    ["java", "python", "git", "algorithms", "data structures"],
    "HR":                   ["recruitment", "hr", "payroll", "onboarding"],
    "Advocate":             ["legal", "litigation", "contracts", "court"],
    "Arts":                 ["creative", "design", "illustration", "portfolio"],
    "Accountant":           ["accounting", "taxation", "tally", "auditing"],
    "Business Analyst":     ["requirements", "stakeholders", "agile", "sql"],
    "DevOps Engineer":      ["docker", "kubernetes", "ci/cd", "aws", "linux"],
    "Mechanical Engineer":  ["autocad", "solidworks", "thermodynamics", "manufacturing"],
    "Sales":                ["crm", "negotiation", "lead generation", "targets"],
    "Health and Fitness":   ["nutrition", "fitness", "training", "wellness"],
    "Civil Engineer":       ["autocad", "construction", "structural", "surveying"],
    "Java Developer":       ["java", "spring", "maven", "hibernate", "microservices"],
    "Network Security":     ["firewall", "vpn", "ethical hacking", "penetration testing"],
    "Automation Testing":   ["selenium", "pytest", "testng", "qa", "automation"],
    "Electrical Engineer":  ["circuit", "plc", "electrical", "embedded systems"],
    "Operations Manager":   ["operations", "supply chain", "logistics", "process improvement"],
    "Python Developer":     ["python", "django", "flask", "rest api", "postgresql"],
    "DotNet Developer":     ["c#", ".net", "asp.net", "entity framework", "azure"],
    "Database":             ["sql", "mysql", "postgresql", "oracle", "database design"],
    "Hadoop":               ["hadoop", "spark", "hive", "mapreduce", "hdfs"],
    "ETL Developer":        ["etl", "informatica", "talend", "sql", "data warehouse"],
    "Blockchain":           ["solidity", "ethereum", "smart contracts", "web3"],
    "Testing":              ["manual testing", "test cases", "bug tracking", "jira"],
    "PMO":                  ["project management", "pmp", "ms project", "risk management"],
}


# ── Pydantic schema for Gemini structured output ───────────────
if LANGCHAIN_AVAILABLE:
    from pydantic import BaseModel as PydanticBaseModel
    from typing import List

    class GeminiATSResult(PydanticBaseModel):
        match_percentage: int
        missing_critical_skills: List[str]
        resume_red_flags: List[str]
        candidate_summary: str

        @field_validator("match_percentage")
        @classmethod
        def cap_generous_score(cls, v, info):
            missing = info.data.get("missing_critical_skills", [])
            if v > 85 and missing:
                return 84
            return max(0, min(100, v))


# ══════════════════════════════════════════════════════════════
class InferenceService:
    """Unified inference service for all three models."""

    def __init__(self):
        self._ml_cache: dict = {}
        self._gemini_chain = None
        self.gemini_available = False
        self._init_gemini()

    # ── Gemini init ────────────────────────────────────────────
    def _init_gemini(self):
        if not LANGCHAIN_AVAILABLE:
            print("⚠  LangChain not installed — Gemini model disabled.")
            return
        if not GOOGLE_API_KEY:
            print("⚠  GOOGLE_API_KEY not set — Gemini model disabled. Add it to .env for LLM analysis.")
            return
        try:
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=GOOGLE_API_KEY,
                temperature=0.0,
            )
            structured_llm = llm.with_structured_output(GeminiATSResult)

            system_prompt = (
                "You are a strict, senior ATS (Applicant Tracking System) evaluator. "
                "Evaluate the resume rigorously against the job description and category skills. "
                "Do NOT be generous. Penalise for missing skills and vague experience."
            )

            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human",
                 "RESUME:\n{resume}\n\n"
                 "JOB DESCRIPTION:\n{jd}\n\n"
                 "CATEGORY:\n{category}\n\n"
                 "EXPECTED SKILLS FOR CATEGORY:\n{skills}")
            ])

            self._gemini_chain = prompt | structured_llm
            self.gemini_available = True
            print("✅ Gemini AI model initialized successfully.")
        except Exception as e:
            print(f"⚠  Gemini init failed: {e}")
            self.gemini_available = False

    # ── Load ML model from disk ────────────────────────────────
    def _load_ml_model(self, model_id: str):
        if model_id in self._ml_cache:
            return self._ml_cache[model_id]

        config = ML_MODELS[model_id]
        paths = {
            "model":      os.path.join(MODEL_DIR, config["model"]),
            "vectorizer": os.path.join(MODEL_DIR, config["vectorizer"]),
            "encoder":    os.path.join(MODEL_DIR, config["encoder"]),
        }

        for key, path in paths.items():
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Model file not found: {path}\n"
                    "Run:  cd backend && python train.py"
                )

        bundle = (
            joblib.load(paths["model"]),
            joblib.load(paths["vectorizer"]),
            joblib.load(paths["encoder"]),
        )
        self._ml_cache[model_id] = bundle
        return bundle

    @staticmethod
    def _confidence_to_ats_score(confidence_pct: float, n_classes: int) -> int:
        """Scale top-class probability to 0–95 ATS score (above random guess → higher)."""
        if n_classes <= 1:
            return int(min(95, max(0, round(confidence_pct))))
        baseline = 100.0 / n_classes
        if confidence_pct <= baseline:
            return int(round(confidence_pct))
        scaled = (confidence_pct - baseline) / (100.0 - baseline) * 100.0
        return int(min(95, max(0, round(scaled))))

    # ── ML prediction ──────────────────────────────────────────
    def _predict_ml(self, resume_text: str, model_id: str) -> dict:
        model, vectorizer, encoder = self._load_ml_model(model_id)

        cleaned = clean_resume_text(resume_text)
        vec = vectorizer.transform([cleaned])

        pred_idx = model.predict(vec)[0]
        category = encoder.inverse_transform([pred_idx])[0]

        n_classes = len(encoder.classes_)
        confidence = None
        ats_score = 0

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(vec)[0]
            confidence = round(float(np.max(proba)) * 100, 1)
            ats_score = self._confidence_to_ats_score(confidence, n_classes)

        elif hasattr(model, "decision_function"):
            df = model.decision_function(vec)[0]
            max_df = float(np.max(df)) if hasattr(df, '__len__') else float(df)
            confidence = round(max(0, min(100, (max_df + 2) / 4 * 100)), 1)
            ats_score = self._confidence_to_ats_score(confidence, n_classes)

        return {
            "predicted_category": category,
            "ats_score": ats_score,
            "confidence": confidence,
            "model_used": ML_MODELS[model_id]["name"],
            "model_id": model_id,
            "model_type": "ML",
            "status": "Selected" if ats_score >= 60 else "Not Selected",
            "resume_length": len(resume_text.split()),
        }

    # ── Gemini prediction ──────────────────────────────────────
    def _predict_gemini(self, resume_text: str, job_description: str) -> dict:
        if not self.gemini_available or not self._gemini_chain:
            raise RuntimeError("Gemini model is not available. Check your API key and langchain installation.")

        # First get ML category so Gemini knows the domain
        try:
            ml_result = self._predict_ml(resume_text, "logistic_regression")
            category = ml_result["predicted_category"]
        except Exception:
            category = "General"

        skills = CATEGORY_SKILLS.get(category, ["python", "communication", "teamwork"])

        # If no JD provided, use a generic one
        jd = job_description if job_description.strip() else (
            f"Experienced {category} professional with strong technical and communication skills."
        )

        result: GeminiATSResult = self._gemini_chain.invoke({
            "resume": resume_text[:6000],   # token safety limit
            "jd": jd,
            "category": category,
            "skills": ", ".join(skills),
        })

        ats_score = result.match_percentage
        return {
            "predicted_category": category,
            "ats_score": ats_score,
            "confidence": float(ats_score),
            "model_used": "Gemini AI (Google)",
            "model_id": "gemini",
            "model_type": "LLM",
            "status": "Selected" if ats_score >= 60 else "Not Selected",
            "resume_length": len(resume_text.split()),
            # Gemini-specific extras
            "missing_critical_skills": result.missing_critical_skills,
            "resume_red_flags": result.resume_red_flags,
            "candidate_summary": result.candidate_summary,
        }

    # ── Keyword match helper ───────────────────────────────────
    def match_job_description(self, resume_text: str, job_description: str) -> dict:
        overlap = compute_keyword_overlap(resume_text, job_description)
        score = overlap["keyword_match_score"]

        suggestions = []
        missing = overlap["missing_keywords"]
        if missing:
            suggestions.append(f"Add these missing skills to your resume: {', '.join(missing[:8])}")
        if score < 40:
            suggestions.append("Major gaps found — your resume needs significant alignment with this JD.")
        elif score < 65:
            suggestions.append("Moderate match — add more role-specific keywords from the job description.")
        else:
            suggestions.append("Strong keyword alignment! Minor tweaks may further improve your score.")

        return {
            "job_match_score": score,
            "matched_keywords": overlap["matched_keywords"],
            "missing_keywords": overlap["missing_keywords"],
            "suggestions": suggestions,
        }

    # ── Unified entry point ────────────────────────────────────
    def predict(self, resume_text: str, model_id: str = "logistic_regression", job_description: str = "") -> dict:
        if model_id == "gemini":
            result = self._predict_gemini(resume_text, job_description)
        elif model_id in ML_MODELS:
            result = self._predict_ml(resume_text, model_id)
            # Always append keyword match if JD is provided
            if job_description.strip():
                match = self.match_job_description(resume_text, job_description)
                result.update(match)
        else:
            raise ValueError(f"Unknown model_id: '{model_id}'. Choose from: logistic_regression, random_forest, gemini")

        # For Gemini with JD — also append keyword stats
        if model_id == "gemini" and job_description.strip():
            match = self.match_job_description(resume_text, job_description)
            result["job_match_score"]    = match["job_match_score"]
            result["matched_keywords"]   = match["matched_keywords"]
            result["missing_keywords"]   = match["missing_keywords"]
            result["suggestions"]        = match["suggestions"]

        return result