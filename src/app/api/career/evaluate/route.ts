import { NextRequest } from "next/server";
import { careerProxy } from "@/lib/career-api";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  return careerProxy(request, "/career/evaluate", "GET");
}
