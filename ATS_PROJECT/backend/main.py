from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from schemas.request_schemas import TextPredictRequest, JobMatchRequest
from services.inference import InferenceService
from services.pdf_parser import extract_text_from_pdf

app = FastAPI(
    title="ATS Resume Analyzer API",
    description="AI-powered ATS — Logistic Regression, Random Forest, and Gemini AI",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

inference_service = InferenceService()


# ── Health ─────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "ATS API is running",
        "gemini_available": inference_service.gemini_available
    }


# ── List Models ────────────────────────────────────────────────
@app.get("/models")
def get_models():
    models = [
        {
            "id": "logistic_regression",
            "name": "TF-IDF + Logistic Regression",
            "type": "ML Baseline",
            "description": "Fast, accurate baseline classifier trained on resume dataset"
        },
        {
            "id": "random_forest",
            "name": "TF-IDF + Random Forest",
            "type": "ML Ensemble",
            "description": "Robust ensemble — handles complex resume patterns well"
        },
    ]

    if inference_service.gemini_available:
        models.append({
            "id": "gemini",
            "name": "Gemini AI (Google)",
            "type": "LLM",
            "description": "Deep AI analysis: ATS score, missing skills, red flags, candidate summary"
        })

    return {
        "available_models": models,
        "default_model": "logistic_regression",
        "gemini_available": inference_service.gemini_available
    }


# ── Upload PDF ─────────────────────────────────────────────────
@app.post("/upload-resume")
async def upload_resume(
    file: UploadFile = File(...),
    model_id: str = Form(default="logistic_regression"),
    job_description: str = Form(default="")
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()
    resume_text = extract_text_from_pdf(contents)

    if not resume_text or len(resume_text.strip()) < 50:
        raise HTTPException(
            status_code=422,
            detail="Could not extract sufficient text from the PDF. Try a text-based PDF."
        )

    result = inference_service.predict(
        resume_text,
        model_id=model_id,
        job_description=job_description.strip()
    )
    result["filename"] = file.filename
    return JSONResponse(content=result)


# ── Predict from Raw Text ──────────────────────────────────────
@app.post("/predict-text")
def predict_text(request: TextPredictRequest):
    if not request.resume_text or len(request.resume_text.strip()) < 30:
        raise HTTPException(status_code=400, detail="Resume text is too short.")

    result = inference_service.predict(
        request.resume_text,
        model_id=request.model_id,
        job_description=request.job_description or ""
    )
    return JSONResponse(content=result)


# ── Job Match Only ─────────────────────────────────────────────
@app.post("/match-job")
def match_job(request: JobMatchRequest):
    result = inference_service.match_job_description(
        request.resume_text,
        request.job_description
    )
    return JSONResponse(content=result)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)