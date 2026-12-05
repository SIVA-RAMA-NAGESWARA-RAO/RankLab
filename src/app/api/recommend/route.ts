import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const base = process.env.RANKLAB_API_URL?.trim().replace(/\/+$/, "");
  if (!base) return NextResponse.json({ detail: "The recommendation API has not been connected yet. Please try again later." }, { status: 503 });

  const userId = request.nextUrl.searchParams.get("user_id")?.trim().toLowerCase() ?? "";
  const requestedK = Number(request.nextUrl.searchParams.get("k") ?? "5");
  if (!/^u\d{4}$/.test(userId)) return NextResponse.json({ detail: "Invalid profile ID. Use a sample ID such as u0042." }, { status: 400 });
  if (!Number.isInteger(requestedK) || requestedK < 1 || requestedK > 10) return NextResponse.json({ detail: "The number of results must be between 1 and 10." }, { status: 400 });

  try {
    const upstream = await fetch(`${base}/recommend?user_id=${encodeURIComponent(userId)}&k=${requestedK}`, {
      cache: "no-store",
      signal: AbortSignal.timeout(15000),
      headers: { Accept: "application/json" },
    });
    const body = await upstream.json().catch(() => ({ detail: "The recommendation service returned an invalid response." }));
    if (!upstream.ok) {
      const status = upstream.status === 404 ? 404 : upstream.status === 503 ? 503 : 502;
      return NextResponse.json({ detail: body.detail ?? "The recommendation service could not complete this request." }, { status });
    }
    return NextResponse.json(body, { headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    const timeout = error instanceof Error && error.name === "TimeoutError";
    return NextResponse.json({ detail: timeout ? "The model took too long to respond. The free service may be waking up; please retry." : "The recommendation service is temporarily unreachable. Please try again shortly." }, { status: 503 });
  }
}
