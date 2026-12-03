import { FormEvent, useState } from "react";

type Reports = Record<string, string>;
type Provider = "groq" | "gemini" | "siliconflow";

const reportLabels: Record<string, string> = {
  ats_analysis: "ATS analysis",
  company_research: "Company research",
  jd_match: "Job description match",
  resume_enhancement: "Resume enhancements",
  hr_interview: "HR interview guide",
  technical_interview: "Technical interview guide",
  career_coach: "Career coach roadmap",
  mock_interview: "Mock interview",
  improved_resume: "Improved resume",
};

export default function App() {
  const [role, setRole] = useState("");
  const [company, setCompany] = useState("");
  const [jobDescription, setJobDescription] = useState("");
  const [provider, setProvider] = useState<Provider>("groq");
  const [groqApiKey, setGroqApiKey] = useState("");
  const [geminiApiKey, setGeminiApiKey] = useState("");
  const [siliconFlowApiKey, setSiliconFlowApiKey] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [reports, setReports] = useState<Reports>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    const selectedApiKey = provider === "groq"
      ? groqApiKey
      : provider === "gemini"
        ? geminiApiKey
        : siliconFlowApiKey;
    if (!file || !role || !company || !jobDescription || !selectedApiKey.trim()) {
      setError("Complete every field and select a PDF or DOCX resume.");
      return;
    }

    const form = new FormData();
    form.append("resume", file);
    form.append("role", role);
    form.append("company", company);
    form.append("job_description", jobDescription);
    form.append("provider", provider);
    form.append(`${provider}_api_key`, selectedApiKey.trim());
    setLoading(true);
    setReports({});
    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        body: form,
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Analysis failed.");
      setReports(payload.reports);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Analysis failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="shell">
      <section className="hero">
        <p className="eyebrow">AI CAREER STUDIO</p>
        <h1>Resume-to-Interview Preparation Assistant</h1>
        <p>Turn one resume and one job description into a focused preparation plan.</p>
      </section>

      <form className="panel form" onSubmit={submit}>
        <div className="field-grid">
          <label>Target role<input value={role} onChange={(e) => setRole(e.target.value)} placeholder="Software Engineer" /></label>
          <label>Company<input value={company} onChange={(e) => setCompany(e.target.value)} placeholder="Example Corp" /></label>
          <label>Provider<select value={provider} onChange={(e) => setProvider(e.target.value as Provider)}><option value="groq">Groq</option><option value="gemini">Google Gemini</option><option value="siliconflow">SiliconFlow</option></select></label>
          {provider === "groq" && <label>Groq API key <a href="https://console.groq.com/keys" target="_blank" rel="noreferrer">Get a key</a><input type="password" value={groqApiKey} onChange={(e) => setGroqApiKey(e.target.value)} placeholder="gsk_..." /></label>}
          {provider === "gemini" && <label>Google Gemini API key <a href="https://aistudio.google.com/app/apikey" target="_blank" rel="noreferrer">Get a key</a><input type="password" value={geminiApiKey} onChange={(e) => setGeminiApiKey(e.target.value)} placeholder="AIza..." /></label>}
          {provider === "siliconflow" && <label>SiliconFlow API key <a href="https://cloud.siliconflow.cn/account/ak" target="_blank" rel="noreferrer">Get a key</a><input type="password" value={siliconFlowApiKey} onChange={(e) => setSiliconFlowApiKey(e.target.value)} placeholder="sk-..." /></label>}
        </div>
        <label>Resume<input type="file" accept=".pdf,.docx" onChange={(e) => setFile(e.target.files?.[0] ?? null)} /></label>
        <label>Job description<textarea value={jobDescription} onChange={(e) => setJobDescription(e.target.value)} rows={8} placeholder="Paste the complete job description..." /></label>
        {error && <p className="error">{error}</p>}
        <button disabled={loading}>{loading ? "Generating reports…" : "Start analysis"}</button>
      </form>

      {loading && <section className="panel loading">The backend is running the analysis agents. This may take a few minutes.</section>}
      {Object.keys(reports).length > 0 && <section className="reports"><h2>Preparation reports</h2><div className="report-grid">{Object.entries(reports).map(([key, value]) => <article className="panel report" key={key}><h3>{reportLabels[key] ?? key}</h3><pre>{value}</pre><a download={`${key}.txt`} href={`data:text/plain;charset=utf-8,${encodeURIComponent(value)}`}>Download report</a></article>)}</div></section>}
    </main>
  );
}
