/* ── CONFIG ──────────────────────────────────────────────────── */
const API_BASE = "http://localhost:8000";

/* ── STATE ───────────────────────────────────────────────────── */
let selectedModel = "logistic_regression";
let selectedFile  = null;
let activeTab     = "pdf";

/* ── ELEMENTS ────────────────────────────────────────────────── */
const dropZone       = document.getElementById("dropZone");
const fileInput      = document.getElementById("fileInput");
const fileInfo       = document.getElementById("fileInfo");
const resumeText     = document.getElementById("resumeText");
const jobDescription = document.getElementById("jobDescription");
const analyzeBtn     = document.getElementById("analyzeBtn");
const errorMsg       = document.getElementById("errorMsg");
const themeToggle    = document.getElementById("themeToggle");
const resetBtn       = document.getElementById("resetBtn");

const placeholderState = document.getElementById("placeholderState");
const loadingState     = document.getElementById("loadingState");
const resultsContent   = document.getElementById("resultsContent");

/* ── THEME ───────────────────────────────────────────────────── */
const html = document.documentElement;
const savedTheme = localStorage.getItem("ats-theme") || "light";
html.setAttribute("data-theme", savedTheme);
themeToggle.textContent = savedTheme === "dark" ? "☀" : "☾";

themeToggle.addEventListener("click", () => {
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  localStorage.setItem("ats-theme", next);
  themeToggle.textContent = next === "dark" ? "☀" : "☾";
});

/* ── FETCH AVAILABLE MODELS ON LOAD ──────────────────────────── */
window.addEventListener("load", async () => {
  try {
    const res = await fetch(`${API_BASE}/models`);
    const data = await res.json();
    buildModelSelector(data.available_models);
  } catch {
    // Backend not yet running — use static defaults
  }
});

function buildModelSelector(models) {
  const container = document.getElementById("modelSelector");
  container.innerHTML = "";
  models.forEach((m, i) => {
    const div = document.createElement("div");
    div.className = `model-option${i === 0 ? " selected" : ""}`;
    div.dataset.model = m.id;
    div.innerHTML = `
      <span class="model-dot"></span>
      <div>
        <strong>${m.name}</strong>
        <small>${m.type} · ${m.description}</small>
      </div>`;
    div.addEventListener("click", () => {
      document.querySelectorAll(".model-option").forEach(o => o.classList.remove("selected"));
      div.classList.add("selected");
      selectedModel = m.id;
    });
    container.appendChild(div);
  });
  // Keep selectedModel in sync
  selectedModel = models[0]?.id || "logistic_regression";
}

/* ── TAB SWITCH ──────────────────────────────────────────────── */
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
    btn.classList.add("active");
    activeTab = btn.dataset.tab;
    document.getElementById(`tab-${activeTab}`).classList.add("active");
    clearError();
  });
});

/* ── DROP ZONE ───────────────────────────────────────────────── */
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover",  e => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files[0]) handleFileSelect(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) handleFileSelect(fileInput.files[0]);
});

function handleFileSelect(file) {
  if (!file.name.endsWith(".pdf")) { showError("Only PDF files are supported."); return; }
  selectedFile = file;
  fileInfo.textContent = `📎 ${file.name}  (${(file.size / 1024).toFixed(1)} KB)`;
  clearError();
}

/* ── ANALYZE ─────────────────────────────────────────────────── */
analyzeBtn.addEventListener("click", runAnalysis);

async function runAnalysis() {
  clearError();
  if (activeTab === "pdf"  && !selectedFile)              { showError("Please upload a PDF resume."); return; }
  if (activeTab === "text" && !resumeText.value.trim())   { showError("Please paste your resume text."); return; }

  setLoading(true);
  try {
    const data = activeTab === "pdf" ? await uploadPDF() : await predictText();
    renderResults(data);
  } catch (err) {
    showError(err.message || "Something went wrong. Is the backend running on port 8000?");
    setLoading(false);
    showState("placeholder");
  }
}

async function uploadPDF() {
  const form = new FormData();
  form.append("file", selectedFile);
  form.append("model_id", selectedModel);
  form.append("job_description", jobDescription.value.trim());

  const res = await fetch(`${API_BASE}/upload-resume`, { method: "POST", body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Server error ${res.status}`);
  }
  return res.json();
}

async function predictText() {
  const payload = {
    resume_text:     resumeText.value.trim(),
    model_id:        selectedModel,
    job_description: jobDescription.value.trim() || null,
  };
  const res = await fetch(`${API_BASE}/predict-text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Server error ${res.status}`);
  }
  return res.json();
}

/* ── RENDER RESULTS ──────────────────────────────────────────── */
function renderResults(data) {
  setLoading(false);
  showState("results");

  const score = data.ats_score ?? 0;

  // ── Score ring ─────────────────────────────────────────────
  const ring = document.getElementById("ringFill");
  const circumference = 314;
  ring.style.strokeDashoffset = circumference;
  ring.style.stroke = score >= 75 ? "#28a062" : score >= 50 ? "#e8a020" : "#e05555";
  setTimeout(() => {
    ring.style.strokeDashoffset = circumference - (score / 100) * circumference;
  }, 60);

  animateCounter("scoreNum", 0, score, 1200);

  // ── Status badge ───────────────────────────────────────────
  const badge = document.getElementById("statusBadge");
  badge.textContent = data.status || "—";
  badge.className   = "status-badge " + (data.status === "Selected" ? "selected" : "rejected");

  // ── Meta row ───────────────────────────────────────────────
  setText("metaCategory",   data.predicted_category || "—");
  setText("metaConfidence", data.confidence != null ? `${data.confidence}%` : "—");
  setText("metaModel",      data.model_used || "—");
  setText("metaWords",      data.resume_length != null ? `${data.resume_length} words` : "—");

  // ── ATS score bar ──────────────────────────────────────────
  setText("scoreBarVal", `${score}%`);
  setTimeout(() => { document.getElementById("scoreBarFill").style.width = `${score}%`; }, 100);

  // ── Gemini-only extras ─────────────────────────────────────
  const geminiSection = document.getElementById("geminiSection");
  if (data.model_id === "gemini" && (data.candidate_summary || data.resume_red_flags?.length)) {
    geminiSection.classList.remove("hidden");

    // Summary
    const summaryEl = document.getElementById("geminiSummary");
    summaryEl.textContent = data.candidate_summary || "No summary available.";

    // Red flags
    const flagsEl = document.getElementById("geminiFlags");
    if (data.resume_red_flags?.length) {
      flagsEl.innerHTML = data.resume_red_flags
        .map(f => `<li class="flag-item">⚠ ${f}</li>`).join("");
      document.getElementById("geminiRedFlagsWrap").classList.remove("hidden");
    } else {
      document.getElementById("geminiRedFlagsWrap").classList.add("hidden");
    }

    // Missing skills from Gemini
    const missingGemini = document.getElementById("geminiMissingSkills");
    if (data.missing_critical_skills?.length) {
      missingGemini.innerHTML = data.missing_critical_skills
        .map(s => `<span class="kw-tag missing">${s}</span>`).join("");
      document.getElementById("geminiMissingWrap").classList.remove("hidden");
    } else {
      document.getElementById("geminiMissingWrap").classList.add("hidden");
    }
  } else {
    geminiSection.classList.add("hidden");
  }

  // ── JD keyword match section ───────────────────────────────
  const jdSection = document.getElementById("jdMatchSection");
  if (data.job_match_score != null) {
    jdSection.classList.remove("hidden");
    const jdScore = data.job_match_score;
    setText("jdMatchVal", `${jdScore}%`);
    setTimeout(() => { document.getElementById("jdMatchFill").style.width = `${jdScore}%`; }, 200);

    renderTags("matchedKeywords", data.matched_keywords || [], "matched");
    renderTags("missingKeywords", data.missing_keywords || [], "missing");

    document.getElementById("suggestionsBox").innerHTML =
      (data.suggestions || []).map(s => `<p class="suggestion-item">💡 ${s}</p>`).join("");
  } else {
    jdSection.classList.add("hidden");
  }
}

/* ── HELPERS ─────────────────────────────────────────────────── */
function renderTags(containerId, tags, cls) {
  const el = document.getElementById(containerId);
  el.innerHTML = tags.length
    ? tags.map(t => `<span class="kw-tag ${cls}">${t}</span>`).join("")
    : `<span style="font-size:.8rem;opacity:.6">None</span>`;
}

function animateCounter(id, from, to, dur) {
  const el = document.getElementById(id);
  const start = performance.now();
  const run = now => {
    const t = Math.min((now - start) / dur, 1);
    el.textContent = Math.round(from + (to - from) * (1 - Math.pow(1 - t, 3)));
    if (t < 1) requestAnimationFrame(run);
  };
  requestAnimationFrame(run);
}

function showState(state) {
  placeholderState.classList.add("hidden");
  loadingState.classList.add("hidden");
  resultsContent.classList.add("hidden");
  if (state === "placeholder") placeholderState.classList.remove("hidden");
  if (state === "loading")     loadingState.classList.remove("hidden");
  if (state === "results")     resultsContent.classList.remove("hidden");
}

function setLoading(on) {
  analyzeBtn.disabled = on;
  analyzeBtn.querySelector(".btn-text").textContent = on ? "Analyzing…" : "Analyze Resume";
  if (on) showState("loading");
}

function setText(id, val) { const el = document.getElementById(id); if (el) el.textContent = val; }
function showError(msg)   { errorMsg.textContent = msg; }
function clearError()     { errorMsg.textContent = ""; }

/* ── RESET ───────────────────────────────────────────────────── */
resetBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInfo.textContent = "";
  fileInput.value = "";
  resumeText.value = "";
  jobDescription.value = "";
  showState("placeholder");
  clearError();
  document.getElementById("scoreBarFill").style.width = "0%";
  document.getElementById("jdMatchFill").style.width  = "0%";
});