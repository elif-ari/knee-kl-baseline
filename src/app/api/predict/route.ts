import { NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/db";
import { fetchAIPrediction } from "@/lib/api";

export async function POST(req: NextRequest) {
  try {
    const formData = await req.formData();

    const age = Number(formData.get("age"));
    const gender = formData.get("gender") as string;
    const height = Number(formData.get("height"));
    const weight = Number(formData.get("weight"));
    const surgeryDate = formData.get("surgeryDate") as string;
    const patientId = formData.get("patientId") as string;
    const xrayFile = formData.get("xray") as File | null;

    const bmi = weight / (height / 100) ** 2;

    // Röntgen varsa base64'e çevir
    let xrayBase64: string | undefined;
    let xrayPath: string | undefined;

    if (xrayFile) {
      const buffer = await xrayFile.arrayBuffer();
      xrayBase64 = Buffer.from(buffer).toString("base64");
      xrayPath = xrayFile.name;
    }

    // AI modeline gönder
    const aiResult = await fetchAIPrediction({
      age,
      gender,
      height,
      weight,
      bmi,
      surgeryDate,
      xrayBase64,
    });

    // DB'ye kaydet
    const prediction = await prisma.prediction.create({
      data: {
        patientId,
        score: aiResult.score,
        durationMin: aiResult.durationMin,
        durationMax: aiResult.durationMax,
        confidence: aiResult.confidence,
        xrayPath,
      },
    });

    return NextResponse.json({
      prediction,
      factors: aiResult.factors,
    });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: "Tahmin alınamadı" }, { status: 500 });
  }
}
