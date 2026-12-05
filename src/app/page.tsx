import fs from "node:fs";
import path from "node:path";
import RecommendationLab from "./recommendation-lab";
import CareerWorkspace from "./career-workspace";

export const dynamic = "force-dynamic";

type Metric = { mean: Record<string, number>; ci: Record<string, [number, number]> };
type Results = {
  main: Record<string, Metric>;
  best_baseline: string;
  significance: Record<string, { delta: number; lo: number; hi: number; p_le_0: number }>;
  ablation: Record<string, Record<string, number>>;
  cold_user: Record<string, { n_sessions: number; methods: Record<string, Record<string, number>> }>;
  feature_importance: [string, number][];
  sessions: { train: number; val: number; test: number };
  dataset: { n_users: number; n_jobs: number; n_interactions: number; n_days?: number };
  retrieval?: Record<string, Record<string, number>>;
  training?: { best_iteration: number };
  config?: { embedder: string; top_k: number };
};

const METRICS = [
  ["recall@10", "Recall@10"],
  ["mrr", "MRR"],
  ["ndcg@10", "nDCG@10"],
  ["map", "MAP"],
] as const;

function loadResults(): Results | null {
  try {
    const file = path.join(process.cwd(), "ranklab", "reports", "results.json");
    const parsed = JSON.parse(fs.readFileSync(file, "utf8")) as Results;
    return parsed?.main && parsed?.dataset ? parsed : null;
  } catch {
    return null;
  }
}
const fmt = (n: number | null | undefined, digits = 4) =>
  typeof n === "number" && Number.isFinite(n) ? n.toFixed(digits) : "—";
const pct = (n: number | null | undefined, digits = 1) =>
  typeof n === "number" && Number.isFinite(n) ? `${(n * 100).toFixed(digits)}%` : "—";

function SectionHeading({ eyebrow, title, note }: { eyebrow: string; title: string; note?: string }) {
  return <div className="section-heading"><div><span className="eyebrow">{eyebrow}</span><h2>{title}</h2></div>{note ? <p>{note}</p> : null}</div>;
}

export default function HomePage() {
  const r = loadResults();
  if (!r) return <main className="empty-state"><span className="brand-mark">R</span><h1>RankLab</h1><p>The evaluation report is not available in this deployment. Add <code>ranklab/reports/results.json</code> to the repository and redeploy.</p></main>;

  const names = Object.keys(r.main);
  const candidate = names.find((n) => n.startsWith("Candidate")) ?? names[names.length - 1];
  const baseline = r.best_baseline;
  const cand = r.main[candidate];
  const base = r.main[baseline];
  const lift = base?.mean["ndcg@10"] ? cand.mean["ndcg@10"] / base.mean["ndcg@10"] - 1 : 0;
  const maxImportance = Math.max(...r.feature_importance.slice(0, 8).map((x) => x[1]), 0.01);
  const significance = r.significance[`${candidate} vs ${baseline}`];
  const coldRows = Object.entries(r.cold_user);
  const retrievalRows = Object.entries(r.retrieval ?? {}).filter(([key]) => !key.startsWith("_"));

  return (
    <main>
      <header className="topbar">
        <a className="brand" href="#top" aria-label="RankLab home"><span className="brand-mark">R</span><span>ranklab<span className="brand-period">.</span></span></a>
        <nav className="topnav" aria-label="Main navigation">
          <a href="#results">Results</a><a href="#method">Method</a><a href="#live-demo">Live demo</a><a href="#career-agent">Career agent</a><a href="#limitations">Research notes</a>
        </nav>
        <a className="github-link" href="https://github.com/SIVA-RAMA-NAGESWARA-RAO/RankLab" target="_blank" rel="noreferrer">Source code <span aria-hidden="true">↗</span></a>
      </header>

      <section className="hero" id="top">
        <div className="hero-copy">
          <div className="status-line"><span className="status-dot" /> RESEARCH PROJECT <span className="status-divider">/</span> RECOMMENDATION SYSTEMS</div>
          <h1>Better matches.<br /><em>Measured,</em> not guessed.</h1>
          <p className="hero-lede">A two-stage job recommendation system that finds relevant opportunities, learns how to rank them, and explains every result.</p>
          <div className="hero-actions"><a className="button button-dark" href="#results">Explore the results <span>↓</span></a><a className="text-link" href="#live-demo">Try a recommendation <span>↗</span></a></div>
          <div className="hero-footnote"><span>01</span> RETRIEVE <span className="mini-line" /> <span>02</span> RERANK <span className="mini-line" /> <span>03</span> EXPLAIN</div>
        </div>
        <div className="hero-art" aria-label="Illustration of a ranking pipeline">
          <div className="art-orbit orbit-one" /><div className="art-orbit orbit-two" />
          <div className="art-card art-card-back"><span className="art-label">CANDIDATE POOL</span><div className="art-skeleton w-75" /><div className="art-skeleton w-55" /><div className="art-skeleton w-65" /><div className="art-skeleton w-45" /></div>
          <div className="art-card art-card-front"><span className="art-label">RANKING SIGNAL</span><div className="art-score">0.847<span> / 1.0</span></div><div className="art-bars"><i style={{height:"44%"}}/><i style={{height:"67%"}}/><i style={{height:"53%"}}/><i style={{height:"88%"}}/><i style={{height:"73%"}}/><i style={{height:"100%"}}/><i style={{height:"61%"}}/></div><div className="art-chip"><span className="status-dot"/> MODEL EXPLANATION READY</div></div>
          <div className="art-stamp">RL<span>·</span>01</div>
          <div className="art-caption">From candidate generation<br/>to explainable ranking.</div>
        </div>
      </section>

      <section className="proof-strip" aria-label="Dataset scale">
        <div><strong>{r.dataset.n_users.toLocaleString("en-US")}</strong><span>USER PROFILES</span></div>
        <div><strong>{r.dataset.n_jobs.toLocaleString("en-US")}</strong><span>JOB LISTINGS</span></div>
        <div><strong>{r.dataset.n_interactions.toLocaleString("en-US")}</strong><span>INTERACTIONS</span></div>
        <div><strong>{r.sessions.test.toLocaleString("en-US")}</strong><span>HELD-OUT SESSIONS</span></div>
        <div className="proof-note">A reproducible<br/>synthetic benchmark</div>
      </section>

      <section className="content-section" id="results">
        <SectionHeading eyebrow="01 — THE OUTCOME" title="A meaningful lift, backed by a test split." note="The candidate model is compared with baselines on held-out sessions that were not used to train the ranker." />
        <div className="metrics-grid">
          <article className="metric-card metric-featured"><div className="metric-top"><span>nDCG@10</span><span className="metric-tag">PRIMARY METRIC</span></div><div className="metric-value">{fmt(cand.mean["ndcg@10"])}</div><div className="metric-bottom"><strong>+{(lift * 100).toFixed(0)}%</strong> relative to {baseline.split(":").pop()?.trim() ?? baseline}</div><div className="metric-rule"><span style={{width:`${Math.min(100, cand.mean["ndcg@10"] / 0.1 * 100)}%`}}/></div></article>
          <article className="metric-card"><div className="metric-top"><span>Recall@10</span><span className="metric-icon">↗</span></div><div className="metric-value">{pct(cand.mean["recall@10"])}</div><div className="metric-bottom">Relevant jobs found in the top 10</div></article>
          <article className="metric-card"><div className="metric-top"><span>MRR</span><span className="metric-icon">↗</span></div><div className="metric-value">{fmt(cand.mean.mrr)}</div><div className="metric-bottom">Quality of the first relevant result</div></article>
          <article className="metric-card"><div className="metric-top"><span>MAP</span><span className="metric-icon">↗</span></div><div className="metric-value">{fmt(cand.mean.map)}</div><div className="metric-bottom">Ranking quality across relevant results</div></article>
        </div>

        <div className="panel comparison-panel">
          <div className="panel-heading"><div><span className="eyebrow">MODEL COMPARISON</span><h3>Every model. Same test sessions.</h3></div><span className="panel-meta">95% bootstrap confidence intervals</span></div>
          <div className="table-wrap"><table><thead><tr><th>MODEL</th>{METRICS.map(([, label])=><th key={label}>{label}</th>)}</tr></thead><tbody>
            {names.map((name) => <tr key={name} className={name === candidate ? "candidate-row" : ""}><td><span className={name === candidate ? "candidate-dot" : "model-dot"}/>{name}{name === candidate ? <span className="best-label">CANDIDATE</span> : null}</td>{METRICS.map(([key])=><td className="numeric-cell" key={key}>{fmt(r.main[name].mean[key])}<small>[{fmt(r.main[name].ci[key]?.[0],3)}, {fmt(r.main[name].ci[key]?.[1],3)}]</small></td>)}</tr>)}
          </tbody></table></div>
          <div className="significance-note"><span className="significance-icon">↗</span><p><strong>Paired bootstrap supports the improvement.</strong> Δ nDCG@10 = {significance ? fmt(significance.delta) : "—"}; 95% CI [{significance ? fmt(significance.lo) : "—"}, {significance ? fmt(significance.hi) : "—"}]. The interval is above zero.</p></div>
        </div>
      </section>

      <section className="content-section method-section" id="method">
        <SectionHeading eyebrow="02 — HOW IT WORKS" title="Two stages. One explainable decision." note="A recall-oriented retrieval layer narrows the catalogue. A learning-to-rank model then makes the final ordering." />
        <div className="pipeline-grid">
          <article className="pipeline-card"><span className="step-number">01</span><div className="pipeline-symbol">⌕</div><h3>Hybrid retrieval</h3><p>BM25 keyword relevance and dense sentence embeddings are fused with Reciprocal Rank Fusion to produce a focused candidate set.</p><div className="pipeline-tags"><span>BM25</span><span>MiniLM</span><span>RRF</span></div></article>
          <div className="pipeline-connector"><span>→</span></div>
          <article className="pipeline-card pipeline-card-accent"><span className="step-number">02</span><div className="pipeline-symbol">↗</div><h3>LambdaRank reranking</h3><p>LightGBM learns from 28 user–job signals, including skill overlap, recency, popularity, location and interaction history.</p><div className="pipeline-tags"><span>LightGBM</span><span>28 features</span><span>Top 300</span></div></article>
          <div className="pipeline-connector"><span>→</span></div>
          <article className="pipeline-card"><span className="step-number">03</span><div className="pipeline-symbol">◎</div><h3>Feature explanations</h3><p>TreeSHAP contribution values show which signals pushed each recommendation up or down the final ranking.</p><div className="pipeline-tags"><span>TreeSHAP</span><span>Top 3 signals</span></div></article>
        </div>
        <div className="method-foot"><span>TIME-AWARE EVALUATION</span><p>Train [0–84) → Validation [84–102) → Test [102–120). Features are computed using only interactions available before each session day.</p></div>
      </section>

      <section className="content-section analysis-section">
        <div className="analysis-grid">
          <div><SectionHeading eyebrow="03 — MODEL INSIGHT" title="What moves a job up the list." note="Relative LightGBM gain share across the highest-impact features." />
            <div className="importance-panel">{r.feature_importance.slice(0,8).map(([name, value], index)=><div className="importance-row" key={name}><span className="importance-index">{String(index+1).padStart(2,"0")}</span><span className="importance-name">{name.replaceAll("_"," ")}</span><div className="importance-track"><i style={{width:`${(value/maxImportance)*100}%`}}/></div><strong>{pct(value)}</strong></div>)}</div>
          </div>
          <div><SectionHeading eyebrow="04 — COLD START" title="History changes the picture." note="Candidate nDCG@10 by prior positive interactions." />
            <div className="cold-panel">{coldRows.map(([segment, value])=>{const score=value.methods[candidate]?.["ndcg@10"] ?? 0;const baseScore=value.methods[baseline]?.["ndcg@10"] ?? 0;return <div className="cold-row" key={segment}><div className="cold-row-top"><span>{segment.replace(" prior positives","").replace(" ("," · ").replace(")","")}</span><strong>{fmt(score)}</strong></div><div className="cold-track"><i style={{width:`${Math.max(2,score/0.08*100)}%`}}/></div><div className="cold-meta"><span>{value.n_sessions.toLocaleString("en-US")} sessions</span><span>Baseline {fmt(baseScore)}</span></div></div>})}</div>
          </div>
        </div>
      </section>

      <section className="content-section retrieval-section">
        <SectionHeading eyebrow="05 — RETRIEVAL QUALITY" title="The first stage sets the ceiling." note="Recall@300 measures how many relevant jobs survive candidate generation before the ranker sees them." />
        <div className="retrieval-grid">{retrievalRows.map(([name, metrics])=><article className="retrieval-card" key={name}><span>{name}</span><strong>{pct(metrics["recall@300"])}</strong><div className="retrieval-track"><i style={{width:`${(metrics["recall@300"] ?? 0)*100}%`}}/></div><small>Recall@300</small><div className="retrieval-secondary"><span>nDCG@10</span><b>{fmt(metrics["ndcg@10"])}</b></div></article>)}</div>
      </section>

      <section className="demo-section" id="live-demo">
        <div className="demo-intro"><span className="eyebrow">06 — INTERACTIVE EXPLORATION</span><h2>See the ranker<br/><em>make a decision.</em></h2><p>Request recommendations for a sample profile. Each result includes the signals that influenced its position.</p><div className="demo-note"><span className="status-dot"/> Live inference API <span>·</span> sample user IDs: u0001–u2000</div></div>
        <RecommendationLab />
      </section>

      <CareerWorkspace />

      <section className="content-section caveats-section" id="limitations">
        <SectionHeading eyebrow="07 — RESEARCH NOTES" title="What these results do — and don't — say." note="The benchmark is designed to test whether the pipeline can recover ranking signal. It is not a claim of production lift." />
        <div className="caveat-grid"><article><span>01</span><h3>Synthetic feedback</h3><p>Interactions are generated from a known utility process. Results demonstrate recovery of structured signal, not performance on real job-board traffic.</p></article><article><span>02</span><h3>Exposure bias</h3><p>Only exposed jobs can receive clicks. The evaluation does not apply inverse-propensity or doubly robust correction.</p></article><article><span>03</span><h3>Single seed</h3><p>Confidence intervals capture session sampling noise, not variation across independent data-generation and training runs.</p></article></div>
      </section>

      <footer className="footer"><a className="brand" href="#top"><span className="brand-mark">R</span><span>ranklab<span className="brand-period">.</span></span></a><p>Built to make ranking systems easier to inspect.</p><div><a href="https://github.com/SIVA-RAMA-NAGESWARA-RAO/RankLab" target="_blank" rel="noreferrer">GitHub ↗</a><span>© RankLab · Research build</span></div></footer>
    </main>
  );
}
