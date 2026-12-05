"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";

type Profile = { user_id: string; name: string; headline: string; skills: string[]; experience_summary: string; target_roles: string[]; location: string };
type Analysis = { job_id: string; job: { title: string; company: string }; fit: { score: number | null; label: string; score_note: string; matched_skills: string[]; missing_or_unverified_skills: string[]; detected_job_skills: string[]; skill_coverage: number }; next_steps: string[] };
type EvalReport = { suite: string; cases: number; passed: number; pass_rate: number; note: string };
type AgentReply = { agent_mode?: string; answer: string; tools_used: { tool: string; status: string }[]; result: { learning_plan?: { duration_weeks: number; weeks: { week: number; focus: string; deliverable: string; proof: string }[] } } };

const emptyProfile: Omit<Profile, "user_id"> = { name: "", headline: "", skills: [], experience_summary: "", target_roles: [], location: "" };

function getBrowserId() {
  const key = "ranklab.career.userId";
  try {
    let value = window.localStorage.getItem(key);
    if (!value) {
      value = typeof crypto !== "undefined" && "randomUUID" in crypto
        ? crypto.randomUUID()
        : "rl-" + Math.random().toString(36).slice(2) + Date.now().toString(36);
      window.localStorage.setItem(key, value);
    }
    return value;
  } catch {
    return "rl-" + Math.random().toString(36).slice(2) + Date.now().toString(36);
  }
}

export default function CareerWorkspace() {
  const [userId, setUserId] = useState("");
  const [profile, setProfile] = useState(emptyProfile);
  const [jobTitle, setJobTitle] = useState("");
  const [company, setCompany] = useState("");
  const [description, setDescription] = useState("");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [agent, setAgent] = useState<AgentReply | null>(null);
  const [evaluation, setEvaluation] = useState<EvalReport | null>(null);
  const [busy, setBusy] = useState<"profile" | "job" | "agent" | "">("");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/api/career/evaluate", { cache: "no-store" })
      .then(async (response) => response.ok ? response.json() : null)
      .then((report) => { if (report) setEvaluation(report); })
      .catch(() => undefined);
    const id = getBrowserId();
    setUserId(id);
    fetch("/api/career/profile?user_id=" + encodeURIComponent(id), { cache: "no-store" })
      .then(async (r) => {
        if (r.status === 404) return null;
        if (!r.ok) throw new Error("Could not load your saved profile.");
        return r.json();
      })
      .then((saved) => {
        if (saved) setProfile({ name: saved.name ?? "", headline: saved.headline ?? "", skills: saved.skills ?? [], experience_summary: saved.experience_summary ?? "", target_roles: saved.target_roles ?? [], location: saved.location ?? "" });
      })
      .catch(() => setNotice("Your profile will be available after the career service is online."));
  }, []);

  const skillText = useMemo(() => profile.skills.join(", "), [profile.skills]);
  const roleText = useMemo(() => profile.target_roles.join(", "), [profile.target_roles]);

  function updateProfile<K extends keyof typeof emptyProfile>(key: K, value: (typeof emptyProfile)[K]) {
    setProfile((current) => ({ ...current, [key]: value }));
  }

  async function saveProfile() {
    setBusy("profile"); setError(""); setNotice("");
    try {
      const response = await fetch("/api/career/profile", {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId, ...profile }),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail ?? "Could not save the profile.");
      setNotice("Profile saved. Your profile is ready for job matching.");
    } catch (e) { setError(e instanceof Error ? e.message : "Profile save failed."); }
    finally { setBusy(""); }
  }

  async function deleteProfile() {
    if (!window.confirm("Delete this saved profile, job descriptions and agent history? This cannot be undone.")) return;
    setBusy("profile"); setError(""); setNotice("");
    try {
      const response = await fetch("/api/career/profile?user_id=" + encodeURIComponent(userId), { method: "DELETE" });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail ?? "Could not delete the saved profile.");
      try { window.localStorage.removeItem("ranklab.career.userId"); } catch { /* memory-only browser context */ }
      setUserId(getBrowserId());
      setProfile(emptyProfile); setAnalysis(null); setAgent(null);
      setNotice("Saved profile, job descriptions and agent history deleted.");
    } catch (e) { setError(e instanceof Error ? e.message : "Profile deletion failed."); }
    finally { setBusy(""); }
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy("job"); setError(""); setNotice(""); setAnalysis(null); setAgent(null);
    try {
      const saved = await fetch("/api/career/profile", {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId, ...profile }),
      });
      if (!saved.ok) {
        const body = await saved.json().catch(() => ({}));
        throw new Error(body.detail ?? "Save your profile before analysing a job.");
      }
      const response = await fetch("/api/career/jobs", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId, title: jobTitle, company, description }),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail ?? "Could not analyse this job description.");
      setAnalysis(body);
      const agentResponse = await fetch("/api/career/agent", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId, job_id: body.job_id, message: "Identify the most important skill gaps and build a practical learning plan for this role." }),
      });
      const agentBody = await agentResponse.json().catch(() => ({}));
      if (agentResponse.ok) setAgent(agentBody);
      else setNotice("Job match completed. The learning-plan tool is temporarily unavailable.");
    } catch (e) { setError(e instanceof Error ? e.message : "Job analysis failed."); }
    finally { setBusy(""); }
  }

  return <section className="career-section" id="career-agent">
    <div className="career-heading">
      <div><span className="eyebrow">07 — CAREER INTELLIGENCE</span><h2>A clearer route from <em>skills to opportunity.</em></h2></div>
      <p>Save your skills once. Paste a role description. RankLab maps evidence, identifies gaps and turns them into a practical plan.</p>
    </div>
    <div className="career-workspace">
      <div className="career-profile-panel">
        <div className="career-panel-top"><div><span className="career-kicker">YOUR CAREER PROFILE</span><h3>Start with your evidence.</h3></div><span className="career-step">01 / 02</span></div>
        <p className="career-helper">Use skills and project evidence you can explain in an interview. Avoid personal contact details.</p>
        <label className="career-field"><span>NAME (OPTIONAL)</span><input value={profile.name} onChange={(e) => updateProfile("name", e.target.value)} maxLength={100} placeholder="Your name"/></label>
        <label className="career-field"><span>HEADLINE</span><input value={profile.headline} onChange={(e) => updateProfile("headline", e.target.value)} maxLength={240} placeholder="e.g. CSE student · Python backend · recommender systems"/></label>
        <label className="career-field"><span>SKILLS (COMMA SEPARATED)</span><input value={skillText} onChange={(e) => updateProfile("skills", e.target.value.split(",").map((x) => x.trim()).filter(Boolean).slice(0,100))} placeholder="Python, SQL, FastAPI, Docker"/></label>
        <label className="career-field"><span>TARGET ROLES</span><input value={roleText} onChange={(e) => updateProfile("target_roles", e.target.value.split(",").map((x) => x.trim()).filter(Boolean).slice(0,20))} placeholder="AI Engineer, Backend Developer"/></label>
        <label className="career-field"><span>LOCATION (OPTIONAL)</span><input value={profile.location} onChange={(e) => updateProfile("location", e.target.value)} maxLength={120} placeholder="Hyderabad / Remote"/></label>
        <label className="career-field"><span>PROJECTS & EXPERIENCE EVIDENCE</span><textarea value={profile.experience_summary} onChange={(e) => updateProfile("experience_summary", e.target.value)} maxLength={8000} rows={5} placeholder="Describe what you built, the tools used, your contribution, tests and measurable outcomes."/></label>
        <button className="career-save" type="button" disabled={!userId || busy !== ""} onClick={saveProfile}>{busy === "profile" ? "Saving…" : "Save career profile"} <span>↗</span></button>
        <button className="career-delete" type="button" disabled={!userId || busy !== ""} onClick={deleteProfile}>Delete saved profile & memory</button>
        <p className="career-privacy">Your profile is linked to an opaque browser ID stored locally. Anyone with that ID can access its saved profile; do not enter sensitive personal data.</p>
      </div>
      <div className="career-job-panel">
        <div className="career-panel-top"><div><span className="career-kicker">ROLE ANALYSIS</span><h3>Bring a job description.</h3></div><span className="career-step">02 / 02</span></div>
        <p className="career-helper">Paste the full description, not just the job title. Analysis is based on detected skills and the evidence you provide.</p>
        <form onSubmit={analyze}>
          <label className="career-field"><span>ROLE TITLE</span><input required value={jobTitle} onChange={(e) => setJobTitle(e.target.value)} maxLength={160} placeholder="Software Engineer Intern"/></label>
          <label className="career-field"><span>COMPANY (OPTIONAL)</span><input value={company} onChange={(e) => setCompany(e.target.value)} maxLength={160} placeholder="Company name"/></label>
          <label className="career-field"><span>JOB DESCRIPTION</span><textarea required minLength={80} maxLength={20000} value={description} onChange={(e) => setDescription(e.target.value)} rows={10} placeholder="Paste responsibilities, requirements, preferred skills and qualifications here…"/></label>
          <button className="career-analyze" type="submit" disabled={!userId || busy !== ""}>{busy === "job" ? "Analysing role…" : "Analyse role & build my plan"} <span>→</span></button>
        </form>
        {error ? <p className="career-error" role="alert">{error}</p> : null}
        {notice ? <p className="career-notice" role="status">{notice}</p> : null}
        {analysis ? <div className="career-results">
          <div className="career-result-head"><div><span className="career-kicker">ROLE FIT · HEURISTIC</span><h4>{analysis.job.title}</h4><p>{analysis.job.company || "Company not specified"}</p></div><div className="career-fit-score">{analysis.fit.score === null ? "—" : analysis.fit.score}<small>/100</small></div></div>
          <p className="career-score-note">{analysis.fit.label}. {analysis.fit.score_note}</p>
          <div className="career-skill-columns">
            <div><span className="career-kicker">MATCHING EVIDENCE</span><div className="career-chips">{analysis.fit.matched_skills.map((skill) => <span className="career-chip matched" key={skill}>{skill}</span>)}</div></div>
            <div><span className="career-kicker">GAPS TO VERIFY</span><div className="career-chips">{analysis.fit.missing_or_unverified_skills.map((skill) => <span className="career-chip gap" key={skill}>{skill}</span>)}</div></div>
          </div>
          {agent?.result.learning_plan ? <div className="career-plan"><span className="career-kicker">YOUR ACTION PLAN · {agent.result.learning_plan.duration_weeks} WEEKS</span>{agent.result.learning_plan.weeks.map((week) => <article key={week.week}><span>WEEK {week.week}</span><div><strong>{week.focus}</strong><p>{week.deliverable}</p><small>Proof: {week.proof}</small></div></article>)}</div> : null}
          <p className="career-agent-answer">{agent?.answer ?? "Your role analysis is ready. The action plan will appear when the agent tool completes."}</p>
          <p className="career-tool-trace">MODE: {agent?.agent_mode ?? "deterministic"} · TOOLS: {agent?.tools_used.map((tool) => tool.tool).join(" · ") ?? "profile + job-description analyser"}</p>
        </div> : <div className="career-empty"><span>↳</span><p>Your role-fit breakdown and learning plan will appear here after analysis.</p></div>}
      </div>
    </div>
    <p className="career-disclaimer">This is a transparent skills heuristic, not an ATS score, hiring prediction or substitute for reading the original job posting. Missing means “not found in the profile text”, not “you cannot do it”.</p>
  </section>;
}
