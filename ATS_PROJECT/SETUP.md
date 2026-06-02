# ATS Pro — Setup & Run Guide

Follow these steps in order to run the project on your machine.

---

## Prerequisites

| Requirement | Notes |
|-------------|--------|
| **Python 3.11+** | Tested on Python 3.14. Use `python3 --version` to check. |
| **Terminal** | macOS Terminal, VS Code integrated terminal, etc. |
| **Dataset** | `UpdatedResumeDataSet.csv` (included in your project folder) |
| **Gemini API key** | Optional — only needed for the Gemini AI model |

---

## Project layout

```
ATS_PROJECT/                    ← open this folder in VS Code
├── UpdatedResumeDataSet.csv    ← your dataset (project root)
├── SETUP.md                    ← this file
├── requirements.txt
├── .env                        ← create from .env.example (Gemini key)
├── venv/                       ← created in step 1
├── backend/
│   ├── main.py                 ← FastAPI app
│   ├── train.py                ← trains ML models
│   ├── UpdatedResumeDataSet.csv  ← symlink to dataset (auto-used)
│   └── models/                 ← .pkl files after training
└── frontend/
    ├── index.html              ← landing page
    ├── dashboard.html          ← resume analyzer
    ├── landing.css
    ├── landing.js
    ├── style.css
    └── app.js
```

---

## Step 1 — Open the project folder

```bash
cd /Users/ayankhan/Desktop/ML/ATS_PROJECT
```

> If your path differs, `cd` into the folder that contains `requirements.txt` and the `backend/` folder.

---

## Step 2 — Create a virtual environment

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

You should see `(venv)` at the start of your terminal prompt.

---

## Step 3 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If **PyMuPDF** fails to install (common on some Python versions), skip it — PDF upload still works via `pdfplumber`:

```bash
pip install fastapi uvicorn python-multipart scikit-learn joblib pandas numpy nltk pdfplumber pydantic python-dotenv langchain-google-genai langchain-core
```

---

## Step 4 — Place the dataset

Your CSV should be at **either** location:

- `ATS_PROJECT/UpdatedResumeDataSet.csv` (project root) — **recommended**
- `ATS_PROJECT/backend/UpdatedResumeDataSet.csv`

The training script auto-detects both paths.

**Required columns:** `Category`, `Resume`

---

## Step 5 — Configure Gemini (optional)

Only needed if you want the **3rd model** (Gemini AI).

1. Copy the example env file:

   ```bash
   cp .env.example .env
   ```

2. Get a free API key: https://aistudio.google.com/apikey

3. Edit `.env`:

   ```
   GOOGLE_API_KEY=your_actual_key_here
   ```

**ML models (Logistic Regression + Random Forest) work without any API key.**

---

## Step 6 — Train the ML models

```bash
cd backend
python train.py
cd ..
```

Expected output:

- `model_lr.pkl`, `vectorizer_lr.pkl`
- `model_rf.pkl`, `vectorizer_rf.pkl`
- `label_encoder.pkl`

All saved in `backend/models/`.

**Custom dataset path:**

```bash
python train.py --data /full/path/to/UpdatedResumeDataSet.csv
```

---

## Step 7 — Start the backend API

Keep the virtual environment activated.

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Leave this terminal **running**. You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

| URL | Purpose |
|-----|---------|
| http://localhost:8000/health | API status |
| http://localhost:8000/docs | Interactive API docs |
| http://localhost:8000/models | List available models |

---

## Step 8 — Open the frontend

Open a **new terminal** (backend keeps running in the first one).

### Option A — Double-click (simplest)

1. Open `frontend/index.html` in Chrome, Safari, or Edge.
2. Click **Open Dashboard** or **Start Analyzing**.

### Option B — VS Code Live Server

1. Install the **Live Server** extension in VS Code.
2. Right-click `frontend/index.html` → **Open with Live Server**.

### Pages

| File | What it is |
|------|------------|
| `frontend/index.html` | Landing page |
| `frontend/dashboard.html` | Resume analyzer (upload, score, results) |

> The frontend calls `http://localhost:8000`. The backend **must** be running before you analyze a resume.

---

## Quick test (terminal)

With the backend running:

```bash
curl http://localhost:8000/health
```

```bash
curl -X POST http://localhost:8000/predict-text \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Python machine learning pandas scikit-learn data science SQL",
    "model_id": "logistic_regression",
    "job_description": "Data scientist with Python and ML experience"
  }'
```

---

## All commands (copy-paste)

**macOS / Linux — first-time setup:**

```bash
cd /Users/ayankhan/Desktop/ML/ATS_PROJECT
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env    # then add your GOOGLE_API_KEY
cd backend && python train.py && cd ..
```

**Every time you run the app:**

Terminal 1 (backend):

```bash
cd /Users/ayankhan/Desktop/ML/ATS_PROJECT
source venv/bin/activate
cd backend
uvicorn main:app --reload --port 8000
```

Terminal 2 (optional — or just open in browser):

```bash
open frontend/index.html
```

---

## API keys summary

| What | Required? | Where |
|------|-----------|--------|
| Kaggle / dataset download | No | CSV already in project |
| Google Gemini (`GOOGLE_API_KEY`) | Only for Gemini model | `.env` in project root |
| Logistic Regression | No | Uses local `.pkl` files |
| Random Forest | No | Uses local `.pkl` files |

---

## Troubleshooting

### `ModuleNotFoundError` when starting the API

```bash
source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### `FileNotFoundError: model_lr.pkl`

Models not trained yet:

```bash
cd backend && python train.py
```

### `Dataset not found`

Ensure `UpdatedResumeDataSet.csv` exists at project root or in `backend/`.

### CORS / “Something went wrong” in the browser

1. Confirm backend is running: http://localhost:8000/health  
2. Dashboard status pill should show **API connected** (green).

### `uvicorn: command not found`

```bash
source venv/bin/activate
pip install uvicorn
```

### Gemini model disabled

- Check `.env` has `GOOGLE_API_KEY=...`
- Restart the backend after editing `.env`

### NLTK errors

Run once — data downloads automatically:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('punkt_tab')"
```

---

## Stopping the app

1. In the terminal running uvicorn, press **Ctrl + C**.
2. Deactivate venv: `deactivate`

---

## Tech stack

- **Backend:** FastAPI, Uvicorn, scikit-learn, NLTK, pdfplumber  
- **Models:** Logistic Regression, Random Forest, Gemini AI  
- **Frontend:** HTML, CSS, JavaScript (no build step)
