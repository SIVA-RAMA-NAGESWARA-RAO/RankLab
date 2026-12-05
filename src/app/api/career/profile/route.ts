import { NextRequest } from "next/server";
import { careerProxy } from "@/lib/career-api";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  return careerProxy(request, "/career/profile/" + encodeURIComponent(request.nextUrl.searchParams.get("user_id") ?? ""), "GET");
}

export async function PUT(request: NextRequest) {
  return careerProxy(request, "/career/profile", "PUT");
}

export async function DELETE(request: NextRequest) {
  const userId = request.nextUrl.searchParams.get("user_id") ?? "";
  if (!/^[A-Za-z0-9_-]{8,80}$/.test(userId)) {
    return Response.json({ detail: "Invalid profile identifier." }, { status: 400 });
  }
  return careerProxy(request, "/career/profile/" + encodeURIComponent(userId), "DELETE");
}
