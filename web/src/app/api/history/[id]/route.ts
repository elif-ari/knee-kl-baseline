import { NextRequest, NextResponse } from "next/server";
import { getToken } from "next-auth/jwt";
import { prisma } from "@/lib/db";
import jwt from "jsonwebtoken";

export async function GET(
  req: NextRequest,
  { params }: { params: { id: string } },
) {
  let userEmail: string | null = null;

  // 1. Next Auth session (web)
  const nextAuthToken = await getToken({
    req,
    secret: process.env.NEXTAUTH_SECRET,
  });
  if (nextAuthToken?.email) {
    userEmail = nextAuthToken.email as string;
  }

  // 2. Bearer token (mobil)
  if (!userEmail) {
    const authHeader = req.headers.get("authorization");
    const token = authHeader?.startsWith("Bearer ")
      ? authHeader.slice(7)
      : null;
    if (token) {
      try {
        const decoded = jwt.verify(token, process.env.JWT_SECRET!) as {
          email: string;
        };
        userEmail = decoded.email;
      } catch {
        return NextResponse.json({ error: "Geçersiz token" }, { status: 401 });
      }
    }
  }

  if (!userEmail) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const prediction = await prisma.prediction.findUnique({
    where: { id: params.id },
    include: { user: true },
  });

  if (!prediction) {
    return NextResponse.json({ error: "Tahmin bulunamadı" }, { status: 404 });
  }

  if (prediction.user.email !== userEmail) {
    return NextResponse.json({ error: "Forbidden" }, { status: 403 });
  }

  return NextResponse.json(prediction);
}
