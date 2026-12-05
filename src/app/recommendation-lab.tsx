"use client";
import { FormEvent, useEffect, useState } from "react";

type Job = { rank:number; job_id:string; title:string; city:string; score:number; top_features:{feature:string;value:number|null;contribution:number}[] };
type Payload = { user_id:string; as_of_day:number; cold_start:boolean; n_candidates:number; items:Job[] };

export default function RecommendationLab(){
  const [userId,setUserId]=useState("u0042");
  const [data,setData]=useState<Payload|null>(null);
  const [loading,setLoading]=useState(false);
  const [error,setError]=useState("");
  const [apiState,setApiState]=useState<"checking"|"online"|"degraded"|"offline">("checking");

  useEffect(()=>{
    const controller=new AbortController();
    fetch("/api/health",{signal:controller.signal,cache:"no-store"})
      .then(async response=>{if(!response.ok)throw new Error("API unavailable");const body=await response.json();if(body.career_tools_ready===true){setApiState(body.model_loaded===true?"online":"degraded");return;}if(body.model_loaded===true){setApiState("online");return;}throw new Error("Services are unavailable");})
      .catch(()=>{if(!controller.signal.aborted)setApiState("offline");});
    return ()=>controller.abort();
  },[]);

  async function submit(event:FormEvent<HTMLFormElement>){
    event.preventDefault();
    const clean=userId.trim().toLowerCase();
    if(!/^u\d{4}$/.test(clean)){setError("Use a sample ID such as u0042.");return;}
    setLoading(true);setError("");setData(null);
    try{
      const response=await fetch(`/api/recommend?user_id=${encodeURIComponent(clean)}&k=5`,{cache:"no-store"});
      const body=await response.json().catch(()=>({detail:"The recommendation service returned an unreadable response."}));
      if(!response.ok)throw new Error(body.detail||body.error||"Could not load recommendations.");
      setData(body as Payload);setApiState("online");
    }catch(e){setError(e instanceof Error?e.message:"Something went wrong. Please try again.");setApiState("offline");}
    finally{setLoading(false);}
  }

  return <div className="recommendation-box">
    <div className="recommendation-head"><div><h3>Recommendation explorer</h3><p>Sample profiles from the generated benchmark dataset.</p></div><span className={`api-status ${apiState==="online"?"": "offline"}`}>{apiState==="checking"?"CHECKING API":apiState==="online"?"● MODEL ONLINE":apiState==="degraded"?"● CAREER TOOLS READY":"● API OFFLINE"}</span></div>
    <form className="recommend-form" onSubmit={submit}><label><span>USER PROFILE ID</span><input value={userId} onChange={e=>setUserId(e.target.value)} placeholder="u0042" autoComplete="off" maxLength={5}/></label><button type="submit" disabled={loading}>{loading?"Ranking…":"Find matches →"}</button></form>
    {error?<div className="demo-message" role="alert">{error}</div>:null}
    {data?<div className="recommend-results"><div className="results-meta"><span>{data.items.length} RECOMMENDATIONS</span><span>{data.cold_start?"COLD-START PROFILE":"PERSONALISED PROFILE"} · {data.n_candidates} CANDIDATES</span></div>
      {data.items.length?data.items.map(job=><article className="job-result" key={job.job_id}><div className="job-result-main"><div><h4>{job.rank}. {job.title}</h4><p>{job.city} · {job.job_id}</p></div><span className="job-score">{job.score.toFixed(3)}</span></div><div className="feature-list">{job.top_features.map((feature,index)=><span className="feature-chip" key={feature.feature+index}>{feature.feature.replaceAll("_"," ")} {feature.contribution>=0?"+":""}{feature.contribution.toFixed(2)}</span>)}</div></article>):<p className="empty-results">No open matches were returned for this profile at the selected time.</p>}
    </div>:!loading&&!error?<p className="empty-results">Enter a sample profile ID and run the ranker to inspect its top matches and feature contributions.</p>:null}
  </div>;
}
