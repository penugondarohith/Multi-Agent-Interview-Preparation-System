"""FastAPI backend for the React interview-preparation client."""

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


PROVIDER_URLS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "siliconflow": "https://api.siliconflow.cn/v1/chat/completions",
}


def _clean_key(value: object) -> str:
    key = str(value or "").strip()
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    if len(key) >= 2 and key[0] == key[-1] and key[0] in {"'", '"'}:
        key = key[1:-1].strip()
    return key


def _request_openai_compatible(
    *,
    provider: str,
    api_key: str,
    model: str,
    system_prompt: str,
    prompt: str,
) -> str:
    response = httpx.post(
        PROVIDER_URLS[provider],
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "Interview Preparation Assistant",
        },
        json={
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=120.0,
    )
    response.raise_for_status()
    payload = response.json()
    try:
        return str(payload["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"{provider} returned an unexpected response.") from exc


def _request_gemini(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    prompt: str,
) -> str:
    response = httpx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json={
            "contents": [{
                "role": "user",
                "parts": [{"text": f"{system_prompt}\n\n{prompt}"}],
            }],
            "generationConfig": {"temperature": 0.2},
        },
        timeout=120.0,
    )
    response.raise_for_status()
    payload = response.json()
    try:
        return str(payload["candidates"][0]["content"]["parts"][0]["text"])
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Google Gemini returned an unexpected response.") from exc


def run_agent(
    *,
    role: str,
    goal: str,
    backstory: str,
    prompt: str,
    expected_output: str,
    provider: str,
    models: dict[str, str],
    keys: dict[str, str],
) -> str:
    system_prompt = (
        f"You are the {role}. Your goal is: {goal}\n"
        f"Background: {backstory}\n"
        f"Return the requested output as: {expected_output}."
    )
    attempts = [provider]
    errors: list[str] = []
    for candidate in attempts:
        api_key = keys.get(candidate, "")
        if not api_key:
            continue
        try:
            if candidate == "gemini":
                return _request_gemini(
                    api_key=api_key,
                    model=models[candidate],
                    system_prompt=system_prompt,
                    prompt=prompt,
                )
            return _request_openai_compatible(
                provider=candidate,
                api_key=api_key,
                model=models[candidate],
                system_prompt=system_prompt,
                prompt=prompt,
            )
        except httpx.HTTPStatusError as exc:
            errors.append(f"{candidate} returned HTTP {exc.response.status_code}")
        except (httpx.HTTPError, RuntimeError) as exc:
            errors.append(f"{candidate} failed: {exc}")

    detail = "; ".join(errors) if errors else f"No API key is configured for {provider}."
    raise HTTPException(status_code=502, detail=f"AI provider request failed: {detail}")


def build_phase_one(
    resume: str,
    role: str,
    company: str,
    jd: str,
    providers: dict[str, str],
    models: dict[str, str],
) -> dict[str, str]:
    jobs: dict[str, Callable[[], str]] = {
        "ats_analysis": lambda: run_agent(
            role="ATS Resume Analyzer", goal="Assess resume ATS readiness.", backstory="Senior ATS consultant.",
            prompt=f"Analyze this resume for the target role. Return an ATS score, three strengths, three weaknesses, missing skills, and recommended projects or certifications.\nResume:\n{resume}\nRole:\n{role}\nJob description:\n{jd}",
            expected_output="Concise ATS analysis", provider=providers["selected"], models=models, keys=providers,
        ),
        "company_research": lambda: run_agent(
            role="Company Research Specialist", goal="Explain hiring expectations for the target company.", backstory="Recruitment research expert.",
            prompt=f"Provide a concise, clearly caveated company and hiring overview for {company} and the {role} role. Include likely technology areas, hiring process, skills, interview pattern, and three preparation tips. Do not invent facts; label assumptions.",
            expected_output="Concise company research", provider=providers["selected"], models=models, keys=providers,
        ),
        "jd_match": lambda: run_agent(
            role="Job Description Match Analyst", goal="Compare the resume with the job description.", backstory="ATS optimization expert.",
            prompt=f"Compare the resume with this job description. Return an estimated match percentage, missing keywords, missing skills, and prioritized improvements.\nResume:\n{resume}\nJob description:\n{jd}",
            expected_output="Concise JD match analysis", provider=providers["selected"], models=models, keys=providers,
        ),
        "resume_enhancement": lambda: run_agent(
            role="Resume Enhancement Expert", goal="Improve role alignment and ATS performance.", backstory="Professional resume writer.",
            prompt=f"Suggest a concise improved summary, skills to add, project improvements, missing keywords, and rewrite suggestions for this candidate.\nResume:\n{resume}\nRole:\n{role}\nJob description:\n{jd}",
            expected_output="Actionable resume enhancements", provider=providers["selected"], models=models, keys=providers,
        ),
        "hr_interview": lambda: run_agent(
            role="HR Interviewer", goal="Prepare behavioral interview responses.", backstory="Senior HR manager.",
            prompt=f"Create five behavioral questions and short answer guidance tailored to this resume, company, and role.\nResume:\n{resume}\nCompany: {company}\nRole: {role}",
            expected_output="HR interview guide", provider=providers["selected"], models=models, keys=providers,
        ),
        "technical_interview": lambda: run_agent(
            role="Technical Interviewer", goal="Prepare role-specific technical questions.", backstory="Senior software engineer.",
            prompt=f"Create five easy-to-hard technical, coding, or project questions with concise answer points for this role.\nResume:\n{resume}\nRole: {role}\nJob description:\n{jd}",
            expected_output="Technical interview guide", provider=providers["selected"], models=models, keys=providers,
        ),
    }
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {name: pool.submit(job) for name, job in jobs.items()}
        return {name: future.result() for name, future in futures.items()}


def build_phase_two(
    inputs: dict[str, str],
    resume: str,
    role: str,
    company: str,
    jd: str,
    providers: dict[str, str],
    models: dict[str, str],
) -> dict[str, str]:
    context = "\n\n".join(f"{name}:\n{value}" for name, value in inputs.items())
    jobs: dict[str, Callable[[], str]] = {
        "career_coach": lambda: run_agent(
            role="Interview Coach", goal="Synthesize a practical preparation plan.", backstory="Career mentor.",
            prompt=f"Synthesize the following findings for {role} at {company}. Return readiness score, strengths, improvement areas, and a 30-day roadmap.\n{context}",
            expected_output="Final interview preparation report", provider=providers["selected"], models=models, keys=providers,
        ),
        "mock_interview": lambda: run_agent(
            role="Mock Interviewer", goal="Simulate a realistic interview.", backstory="Experienced interviewer.",
            prompt=f"Create five interview questions, short sample answers, evaluation criteria, and a readiness score for this candidate.\nRole: {role}\nCompany: {company}\nResume:\n{resume}\nJob description:\n{jd}",
            expected_output="Mock interview report", provider=providers["selected"], models=models, keys=providers,
        ),
        "improved_resume": lambda: run_agent(
            role="Resume Creator", goal="Create a polished, truthful sample resume.", backstory="Expert resume designer.",
            prompt=f"Create a copy-paste-ready markdown resume using only information in the original resume, while applying the enhancement suggestions. Do not fabricate employers, dates, metrics, or skills.\nOriginal resume:\n{resume}\nRole: {role}\nJob description:\n{jd}\nEnhancements:\n{inputs['resume_enhancement']}",
            expected_output="Improved sample resume in Markdown", provider=providers["selected"], models=models, keys=providers,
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
    x_groq_key: str | None = Header(default=None),
    x_gemini_key: str | None = Header(default=None),
    x_siliconflow_key: str | None = Header(default=None),
) -> dict[str, object]:
    form = await request.form()
    resume = form.get("resume")
    role = str(form.get("role", ""))
    company = str(form.get("company", ""))
    job_description = str(form.get("job_description", ""))
    groq_model = str(form.get("groq_model", "llama-3.3-70b-versatile"))
    gemini_model = str(form.get("gemini_model", "gemini-2.5-flash"))
    siliconflow_model = str(form.get("siliconflow_model", "deepseek-ai/DeepSeek-V4-Flash"))
    selected_provider = str(form.get("provider", "groq")).strip().lower()
    # Request.form() returns Starlette's UploadFile implementation.
    if not isinstance(resume, StarletteUploadFile):
        raise HTTPException(status_code=400, detail="A PDF or DOCX resume is required.")
    # Keys are accepted in the multipart form and as headers for Vercel
    # deployments where custom headers may not be forwarded.
    providers: dict[str, str] = {
        "groq": _clean_key(form.get("groq_api_key") or x_groq_key or os.getenv("GROQ_API_KEY")),
        "gemini": _clean_key(form.get("gemini_api_key") or x_gemini_key or os.getenv("GEMINI_API_KEY")),
        "siliconflow": _clean_key(
            form.get("siliconflow_api_key") or x_siliconflow_key or os.getenv("SILICONFLOW_API_KEY")
        ),
    }
    if selected_provider not in PROVIDER_URLS and selected_provider != "gemini":
        raise HTTPException(status_code=400, detail="Choose Groq, Google Gemini, or SiliconFlow.")
    providers["selected"] = selected_provider
    if not providers[selected_provider]:
        raise HTTPException(
            status_code=400,
            detail=f"A {selected_provider.title()} API key is required for the selected provider.",
        )
    models = {
        "groq": groq_model,
        "gemini": gemini_model,
        "siliconflow": siliconflow_model,
    }
    if not role.strip() or not company.strip() or not job_description.strip():
        raise HTTPException(status_code=400, detail="Role, company, and job description are required.")

    try:
        content = await resume.read()
        resume_text = extract_resume(resume.filename or "resume.pdf", content)
        phase_one = build_phase_one(
            resume_text, role.strip(), company.strip(), job_description.strip(), providers, models
        )
        phase_two = build_phase_two(
            phase_one, resume_text, role.strip(), company.strip(), job_description.strip(), providers, models
        )
        return {"inputs": {"role": role.strip(), "company": company.strip()}, "reports": {**phase_one, **phase_two}}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Analysis failed: {exc}") from exc
