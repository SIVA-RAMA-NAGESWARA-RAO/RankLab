import { NextRequest } from "next/server";
import { careerProxy } from "@/lib/career-api";

export const dynamic = "force-dynamic";

export async function POST(request: NextRequest) {
  return careerProxy(request, "/career/agent", "POST");
}
