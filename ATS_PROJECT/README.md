# ATS Resume Analyzer — Full-Stack ML Web App

A production-style Applicant Tracking System with:
- **FastAPI** backend with two ML models (Logistic Regression + Random Forest)
- **TF-IDF** vectorization with keyword extraction
- **PDF upload** support (pdfplumber + PyMuPDF fallback)
- **Modern vanilla JS frontend** — dark/light mode, drag & drop, animated score ring
- Job description vs. resume match scoring + missing keyword detection

---

## Project Structure

```
ATS_PROJECT/
├── backend/
│   ├── main.py                   ← FastAPI app entry point
│   ├── train.py                  ← Train & save both ML models
│   ├── models/                   ← Auto-created; stores .pkl files
│   ├── services/
│   │   ├── preprocess.py         ← Text cleaning, keyword extraction
│   │   ├── inference.py          ← Load models, run predictions
│   │   └── pdf_parser.py         ← PDF → text extraction
│   └── schemas/
│       └── request_schemas.py    ← Pydantic request models
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── requirements.txt
└── README.md
```

---

## Quick Setup (VS Code)

### 1. Create & activate virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download **UpdatedResumeDataSet.csv** from Kaggle:
👉 https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset

Place it inside the `backend/` folder:
```
backend/
└── UpdatedResumeDataSet.csv
```

### 4. Train the ML models

```bash
cd backend
python train.py
```

This creates:
```
backend/models/
├── model_lr.pkl         ← Logistic Regression
├── model_rf.pkl         ← Random Forest
├── vectorizer_lr.pkl
├── vectorizer_rf.pkl
└── label_encoder.pkl
```

You will see accuracy reports for both models printed in the terminal.

### 5. Start the backend server

```bash
# From inside backend/
uvicorn main:app --reload --port 8000

# Or from project root:
uvicorn backend.main:app --reload --port 8000
```

API will be live at: **http://localhost:8000**
Swagger docs at:    **http://localhost:8000/docs**

### 6. Open the frontend

Just open `frontend/index.html` in your browser:
- Double-click the file, OR
- In VS Code: right-click → **Open with Live Server**

The frontend is already configured to connect to `http://localhost:8000`.

---

## API Endpoints

| Method | Endpoint        | Description                          |
|--------|-----------------|--------------------------------------|
| GET    | `/health`       | API status check                     |
| GET    | `/models`       | List available ML models             |
| POST   | `/upload-resume`| Upload PDF → ATS analysis            |
| POST   | `/predict-text` | Paste text → ATS analysis            |
| POST   | `/match-job`    | Resume vs Job Description comparison |

### Example: Test with curl

```bash
# Health check
curl http://localhost:8000/health

# Predict from text
curl -X POST http://localhost:8000/predict-text \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Python machine learning data science pandas scikit-learn",
    "model_id": "logistic_regression",
    "job_description": "Looking for a data scientist with Python and ML skills"
  }'

# Upload PDF
curl -X POST http://localhost:8000/upload-resume \
  -F "file=@your_resume.pdf" \
  -F "model_id=random_forest" \
  -F "job_description=Senior Data Scientist with Python"
```

---

## Common Errors & Fixes

### ❌ `ModuleNotFoundError: No module named 'pdfplumber'`
```bash
pip install pdfplumber PyMuPDF
```

### ❌ `FileNotFoundError: Model file not found: backend/models/model_lr.pkl`
You haven't trained the models yet. Run:
```bash
cd backend && python train.py
```

### ❌ `Dataset not found at 'UpdatedResumeDataSet.csv'`
Download from Kaggle and place in `backend/` folder. Or pass a custom path:
```bash
python train.py --data /path/to/your/dataset.csv
```

### ❌ CORS error in browser
Make sure the backend is running at `http://localhost:8000`. The backend already allows all origins via CORSMiddleware.

### ❌ NLTK resource not found (punkt, stopwords)
```python
import nltk
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("punkt_tab")
```
Or just run the backend once — it auto-downloads NLTK data.

### ❌ `uvicorn: command not found`
```bash
pip install uvicorn
```

---

## Dataset CSV Format

The CSV must have these two columns:

| Column     | Description                          |
|------------|--------------------------------------|
| `Resume`   | Raw resume text                      |
| `Category` | Job category label (e.g., "Data Science") |

---

## Tech Stack

| Layer     | Technology                          |
|-----------|-------------------------------------|
| Backend   | FastAPI + Uvicorn                   |
| ML        | scikit-learn (LR + Random Forest)   |
| NLP       | NLTK + TF-IDF                       |
| PDF       | pdfplumber + PyMuPDF                |
| Frontend  | Vanilla HTML/CSS/JS (no build step) |
| Fonts     | Syne + DM Sans (Google Fonts)       |