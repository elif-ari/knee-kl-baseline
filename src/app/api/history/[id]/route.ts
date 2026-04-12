import { NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/db";

export async function GET(
  _req: NextRequest,
  { params }: { params: { id: string } },
) {
  const prediction = await prisma.prediction.findUnique({
    where: { id: params.id },
    include: { patient: true },
  });

  if (!prediction) {
    return NextResponse.json({ error: "Tahmin bulunamadı" }, { status: 404 });
  }

  return NextResponse.json(prediction);
}
