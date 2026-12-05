import { NextRequest, NextResponse } from "next/server";

const MAX_BODY_BYTES = 28_000;

export async function careerProxy(request: NextRequest, path: string, method: "GET" | "POST" | "PUT" | "DELETE") {
  const base = process.env.RANKLAB_API_URL?.trim().replace(/\/+$/, "");
  if (!base) return NextResponse.json({ detail: "Career service is not configured." }, { status: 503, headers: { "Cache-Control": "no-store" } });

  let body: string | undefined;
  if (method === "POST" || method === "PUT") {
    body = await request.text();
    if (new TextEncoder().encode(body).byteLength > MAX_BODY_BYTES) {
      return NextResponse.json({ detail: "Request is too large. Reduce the profile or job description." }, { status: 413 });
    }
    try { JSON.parse(body); } catch {
      return NextResponse.json({ detail: "Request body must be valid JSON." }, { status: 400 });
    }
  }

  const query = method === "GET" ? request.nextUrl.search : "";
  try {
    const upstream = await fetch(`${base}${path}${query}`, {
      method,
      cache: "no-store",
      signal: AbortSignal.timeout(method === "GET" ? 8000 : 20000),
      headers: { Accept: "application/json", ...(body ? { "Content-Type": "application/json" } : {}) },
      ...(body ? { body } : {}),
    });
    const responseBody = await upstream.json().catch(() => ({ detail: "Career service returned an unreadable response." }));
    return NextResponse.json(responseBody, { status: upstream.status, headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    const timeout = error instanceof Error && error.name === "TimeoutError";
    return NextResponse.json({
      detail: timeout ? "Career service timed out. A free instance may be waking up; retry shortly." : "Career service is temporarily unreachable.",
    }, { status: 503, headers: { "Cache-Control": "no-store" } });
  }
}
