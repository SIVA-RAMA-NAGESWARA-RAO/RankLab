import { NextRequest } from "next/server";
import { careerProxy } from "@/lib/career-api";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  return careerProxy(request, "/career/profile/" + encodeURIComponent(request.nextUrl.searchParams.get("user_id") ?? ""), "GET");
}

export async function PUT(request: NextRequest) {
  return careerProxy(request, "/career/profile", "PUT");
}
