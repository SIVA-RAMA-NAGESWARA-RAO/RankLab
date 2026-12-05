import fs from "node:fs";
import path from "node:path";

export const dynamic = "force-dynamic";

type Ci = [number, number];
type Metrics = Record<string, number>;
type Results = {
  main: Record<string, { mean: Metrics; ci: Record<string, Ci> }>;
  best_baseline: string;
  significance: Record<string, { delta: number; lo: number; hi: number }>;
  ablation: Record<string, Metrics>;
  cold_user: Record<string, { n_sessions: number; methods: Record<string, Metrics> }>;
  feature_importance: [string, number][];
  sessions: { train: number; val: number; test: number };
  dataset: { n_users: number; n_jobs: number; n_interactions: number };
};

const METRICS: [string, string][] = [
  ["recall@10", "Recall@10"],
  ["mrr", "MRR"],
  ["ndcg@10", "nDCG@10"],
  ["map", "MAP"],
];

function load(): Results | null {
  try {
    const p = path.join(process.cwd(), "ranklab", "reports", "results.json");
    return JSON.parse(fs.readFileSync(p, "utf8")) as Results;
  } catch {
    return null;
  }
}

const f = (x: number | null | undefined, d = 4) => (x == null ? "n/a" : x.toFixed(d));

export default function HomePage() {
  const r = load();
  if (!r) {
    return (
      <main className="mx-auto max-w-3xl px-6 py-16">
        <h1 className="text-3xl font-semibold">RankLab</h1>
        <p className="mt-4 text-slate-600">
          No results yet. Run <code>python -m src.pipeline</code> inside <code>ranklab/</code>.
        </p>
      </main>
    );
  }

  const names = Object.keys(r.main);
  const cand = names[names.length - 1];
  const base = r.best_baseline;
  const lift = r.main[cand].mean["ndcg@10"] / r.main[base].mean["ndcg@10"] - 1;
  const maxImp = r.feature_importance[0]?.[1] ?? 1;

  return (
    <main className="mx-auto max-w-5xl px-6 py-12 text-slate-900">
      <p className="text-sm uppercase tracking-widest text-slate-500">Offline evaluation · time-based test split</p>
      <h1 className="mt-2 text-4xl font-semibold">RankLab</h1>
      <p className="mt-3 max-w-3xl text-slate-600">
        Hybrid retrieval (BM25 + sentence embeddings) → LightGBM LambdaRank reranker, evaluated on{" "}
        {r.sessions.test.toLocaleString()} held-out sessions ({r.dataset.n_users.toLocaleString()} users,{" "}
        {r.dataset.n_jobs.toLocaleString()} jobs, {r.dataset.n_interactions.toLocaleString()} interactions, synthetic).
      </p>

      <section className="mt-8 rounded-2xl bg-slate-900 p-6 text-white">
        <div className="text-sm text-slate-300">nDCG@10 lift of candidate over strongest baseline</div>
        <div className="mt-1 text-5xl font-semibold">{(lift * 100).toFixed(1)}%</div>
        <div className="mt-2 text-sm text-slate-300">
          {f(r.main[cand].mean["ndcg@10"])} vs {f(r.main[base].mean["ndcg@10"])} ({base})
        </div>
      </section>

      <h2 className="mt-10 text-xl font-semibold">Baselines vs candidate</h2>
      <div className="mt-3 overflow-x-auto rounded-xl border border-slate-200 bg-white">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-50 text-slate-600">
            <tr>
              <th className="px-4 py-3">Model</th>
              {METRICS.map(([, l]) => (
                <th key={l} className="px-4 py-3">{l}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {names.map((n) => (
              <tr key={n} className={n === cand ? "bg-emerald-50 font-semibold" : "border-t border-slate-100"}>
                <td className="px-4 py-3">{n}</td>
                {METRICS.map(([k]) => (
                  <td key={k} className="px-4 py-3 tabular-nums">
                    {f(r.main[n].mean[k])}
                    <span className="ml-1 text-xs font-normal text-slate-400">
                      [{f(r.main[n].ci[k][0], 3)}, {f(r.main[n].ci[k][1], 3)}]
                    </span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-slate-500">Mean over sessions with 95% bootstrap CI.</p>

      <div className="mt-10 grid gap-8 md:grid-cols-2">
        <section>
          <h2 className="text-xl font-semibold">Cold-start (nDCG@10 by user history)</h2>
          <div className="mt-3 overflow-x-auto rounded-xl border border-slate-200 bg-white">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3 py-2">Segment</th>
                  <th className="px-3 py-2">n</th>
                  <th className="px-3 py-2">Best base</th>
                  <th className="px-3 py-2">Candidate</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(r.cold_user).map(([seg, v]) => (
                  <tr key={seg} className="border-t border-slate-100">
                    <td className="px-3 py-2">{seg}</td>
                    <td className="px-3 py-2 tabular-nums">{v.n_sessions.toLocaleString()}</td>
                    <td className="px-3 py-2 tabular-nums">{f(v.methods[base]["ndcg@10"])}</td>
                    <td className="px-3 py-2 tabular-nums">{f(v.methods[cand]["ndcg@10"])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section>
          <h2 className="text-xl font-semibold">Feature-group ablation (nDCG@10)</h2>
          <div className="mt-3 overflow-x-auto rounded-xl border border-slate-200 bg-white">
            <table className="w-full text-left text-sm">
              <tbody>
                {Object.entries(r.ablation).map(([n, v]) => (
                  <tr key={n} className="border-t border-slate-100 first:border-t-0">
                    <td className="px-3 py-2">{n}</td>
                    <td className="px-3 py-2 tabular-nums">{f(v["ndcg@10"])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <h2 className="mt-10 text-xl font-semibold">What the ranker learned</h2>
      <div className="mt-3 space-y-1.5">
        {r.feature_importance.slice(0, 10).map(([name, g]) => (
          <div key={name} className="flex items-center gap-3 text-sm">
            <code className="w-44 shrink-0 text-slate-700">{name}</code>
            <div className="h-3 flex-1 rounded bg-slate-100">
              <div className="h-3 rounded bg-emerald-500" style={{ width: `${(g / maxImp) * 100}%` }} />
            </div>
            <span className="w-14 text-right tabular-nums text-slate-500">{(g * 100).toFixed(1)}%</span>
          </div>
        ))}
      </div>

      <p className="mt-10 text-xs text-slate-500">
        Source: <code>ranklab/reports/results.json</code>, generated by <code>python -m src.pipeline</code>. The Python
        service (<code>ranklab/src/api.py</code>, <code>GET /recommend</code>) is run separately with uvicorn or Docker.
      </p>
    </main>
  );
}
