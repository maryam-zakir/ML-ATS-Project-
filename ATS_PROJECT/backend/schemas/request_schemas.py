from pydantic import BaseModel
from typing import Optional


class TextPredictRequest(BaseModel):
    resume_text: str
    model_id: str = "logistic_regression"
    job_description: Optional[str] = None


class JobMatchRequest(BaseModel):
    resume_text: str
    job_description: str