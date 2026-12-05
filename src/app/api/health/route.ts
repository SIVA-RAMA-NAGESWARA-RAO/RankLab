import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export async function GET() {
  const base = process.env.RANKLAB_API_URL?.trim().replace(/\/+$/, "");
  if (!base) return NextResponse.json({ status: "not_configured", model_loaded: false, detail: "Recommendation API is not configured yet." }, { status: 503 });
  try {
    const upstream = await fetch(`${base}/health`, { cache: "no-store", signal: AbortSignal.timeout(8000) });
    const body = await upstream.json();
    return NextResponse.json(body, { status: upstream.ok ? 200 : 502, headers: { "Cache-Control": "no-store" } });
  } catch {
    return NextResponse.json({ status: "unavailable", model_loaded: false, detail: "Recommendation service is temporarily unreachable." }, { status: 503 });
  }
}
