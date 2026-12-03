"""FastAPI backend for the React interview-preparation client.

The backend owns resume parsing and OpenRouter agent execution. Keeping these concerns
out of the browser prevents API keys and resume-processing logic from being
embedded in the React bundle.
"""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import httpx

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import UploadFile as StarletteUploadFile

app = FastAPI(title="Interview Preparation API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_resume(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise HTTPException(status_code=400, detail="Only PDF and DOCX resumes are supported.")

    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
            temporary_file.write(content)
            temporary_path = temporary_file.name

        if suffix == ".pdf":
            import pdfplumber

            with pdfplumber.open(temporary_path) as pdf:
                return "\n".join(
                    page_text
                    for page in pdf.pages
                    if (page_text := page.extract_text())
                )

        from docx import Document

        document = Document(temporary_path)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    finally:
        if temporary_path:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass


def run_agent(
    *,
    role: str,
    goal: str,
    backstory: str,
    prompt: str,
    expected_output: str,
    model: str,
    api_key: str,
) -> str:
    model_name = model.removeprefix("openrouter/")
    system_prompt = (
        f"You are the {role}. Your goal is: {goal}\n"
        f"Background: {backstory}\n"
        f"Return the requested output as: {expected_output}."
    )
    response = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.getenv("APP_URL", "http://localhost:5173"),
            "X-Title": "Interview Preparation Assistant",
        },
        json={
            "model": model_name,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=120.0,
    )
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401:
            raise HTTPException(
                status_code=401,
                detail="OpenRouter rejected the API key. Use an active OpenRouter key beginning with sk-or-v1-.",
            ) from exc
        if exc.response.status_code == 402:
            raise HTTPException(
                status_code=402,
                detail="OpenRouter has no available credits for this API key.",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"OpenRouter request failed with status {exc.response.status_code}.",
        ) from exc
    payload = response.json()
    try:
        return str(payload["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("OpenRouter returned an unexpected response.") from exc


def build_phase_one(resume: str, role: str, company: str, jd: str, model: str, key: str) -> dict[str, str]:
    jobs: dict[str, Callable[[], str]] = {
        "ats_analysis": lambda: run_agent(
            role="ATS Resume Analyzer", goal="Assess resume ATS readiness.", backstory="Senior ATS consultant.",
            prompt=f"Analyze this resume for the target role. Return an ATS score, three strengths, three weaknesses, missing skills, and recommended projects or certifications.\nResume:\n{resume}\nRole:\n{role}\nJob description:\n{jd}",
            expected_output="Concise ATS analysis", model=model, api_key=key,
        ),
        "company_research": lambda: run_agent(
            role="Company Research Specialist", goal="Explain hiring expectations for the target company.", backstory="Recruitment research expert.",
            prompt=f"Provide a concise, clearly caveated company and hiring overview for {company} and the {role} role. Include likely technology areas, hiring process, skills, interview pattern, and three preparation tips. Do not invent facts; label assumptions.",
            expected_output="Concise company research", model=model, api_key=key,
        ),
        "jd_match": lambda: run_agent(
            role="Job Description Match Analyst", goal="Compare the resume with the job description.", backstory="ATS optimization expert.",
            prompt=f"Compare the resume with this job description. Return an estimated match percentage, missing keywords, missing skills, and prioritized improvements.\nResume:\n{resume}\nJob description:\n{jd}",
            expected_output="Concise JD match analysis", model=model, api_key=key,
        ),
        "resume_enhancement": lambda: run_agent(
            role="Resume Enhancement Expert", goal="Improve role alignment and ATS performance.", backstory="Professional resume writer.",
            prompt=f"Suggest a concise improved summary, skills to add, project improvements, missing keywords, and rewrite suggestions for this candidate.\nResume:\n{resume}\nRole:\n{role}\nJob description:\n{jd}",
            expected_output="Actionable resume enhancements", model=model, api_key=key,
        ),
        "hr_interview": lambda: run_agent(
            role="HR Interviewer", goal="Prepare behavioral interview responses.", backstory="Senior HR manager.",
            prompt=f"Create five behavioral questions and short answer guidance tailored to this resume, company, and role.\nResume:\n{resume}\nCompany: {company}\nRole: {role}",
            expected_output="HR interview guide", model=model, api_key=key,
        ),
        "technical_interview": lambda: run_agent(
            role="Technical Interviewer", goal="Prepare role-specific technical questions.", backstory="Senior software engineer.",
            prompt=f"Create five easy-to-hard technical, coding, or project questions with concise answer points for this role.\nResume:\n{resume}\nRole: {role}\nJob description:\n{jd}",
            expected_output="Technical interview guide", model=model, api_key=key,
        ),
    }
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {name: pool.submit(job) for name, job in jobs.items()}
        return {name: future.result() for name, future in futures.items()}


def build_phase_two(inputs: dict[str, str], resume: str, role: str, company: str, jd: str, model: str, key: str) -> dict[str, str]:
    context = "\n\n".join(f"{name}:\n{value}" for name, value in inputs.items())
    jobs: dict[str, Callable[[], str]] = {
        "career_coach": lambda: run_agent(
            role="Interview Coach", goal="Synthesize a practical preparation plan.", backstory="Career mentor.",
            prompt=f"Synthesize the following findings for {role} at {company}. Return readiness score, strengths, improvement areas, and a 30-day roadmap.\n{context}",
            expected_output="Final interview preparation report", model=model, api_key=key,
        ),
        "mock_interview": lambda: run_agent(
            role="Mock Interviewer", goal="Simulate a realistic interview.", backstory="Experienced interviewer.",
            prompt=f"Create five interview questions, short sample answers, evaluation criteria, and a readiness score for this candidate.\nRole: {role}\nCompany: {company}\nResume:\n{resume}\nJob description:\n{jd}",
            expected_output="Mock interview report", model=model, api_key=key,
        ),
        "improved_resume": lambda: run_agent(
            role="Resume Creator", goal="Create a polished, truthful sample resume.", backstory="Expert resume designer.",
            prompt=f"Create a copy-paste-ready markdown resume using only information in the original resume, while applying the enhancement suggestions. Do not fabricate employers, dates, metrics, or skills.\nOriginal resume:\n{resume}\nRole: {role}\nJob description:\n{jd}\nEnhancements:\n{inputs['resume_enhancement']}",
            expected_output="Improved sample resume in Markdown", model=model, api_key=key,
        ),
    }
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {name: pool.submit(job) for name, job in jobs.items()}
        return {name: future.result() for name, future in futures.items()}


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(
    request: Request,
    x_openrouter_key: str | None = Header(default=None),
) -> dict[str, object]:
    form = await request.form()
    resume = form.get("resume")
    role = str(form.get("role", ""))
    company = str(form.get("company", ""))
    job_description = str(form.get("job_description", ""))
    model = str(form.get("model", "openrouter/meta-llama/llama-3.3-70b-instruct"))
    # Request.form() returns Starlette's UploadFile implementation.
    if not isinstance(resume, StarletteUploadFile):
        raise HTTPException(status_code=400, detail="A PDF or DOCX resume is required.")
    # Send the key in the multipart form as well as the custom header. Some
    # Vercel service/proxy configurations do not forward custom headers.
    api_key = str(
        form.get("api_key")
        or x_openrouter_key
        or os.getenv("OPENROUTER_API_KEY", "")
    ).strip()
    if api_key.lower().startswith("bearer "):
        api_key = api_key[7:].strip()
    if len(api_key) >= 2 and api_key[0] == api_key[-1] and api_key[0] in {"'", '"'}:
        api_key = api_key[1:-1].strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="An OpenRouter API key is required.")
    if not role.strip() or not company.strip() or not job_description.strip():
        raise HTTPException(status_code=400, detail="Role, company, and job description are required.")

    try:
        content = await resume.read()
        resume_text = extract_resume(resume.filename or "resume.pdf", content)
        phase_one = build_phase_one(resume_text, role.strip(), company.strip(), job_description.strip(), model, api_key)
        phase_two = build_phase_two(phase_one, resume_text, role.strip(), company.strip(), job_description.strip(), model, api_key)
        return {"inputs": {"role": role.strip(), "company": company.strip()}, "reports": {**phase_one, **phase_two}}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Analysis failed: {exc}") from exc
