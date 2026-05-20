import { NextRequest, NextResponse } from 'next/server';
import jwt from 'jsonwebtoken';

import { auth } from '@/auth';
import { prisma } from '@/lib/db';

async function getUserId(req: NextRequest): Promise<string | null> {
  // 1. NextAuth v5 - web kullanıcıları için
  const session = await auth();

  console.log('SESSION USER:', session?.user ?? null);

  if (session?.user?.email) {
    const user = await prisma.user.findUnique({
      where: { email: session.user.email },
      select: { id: true },
    });

    if (user?.id) {
      return user.id;
    }
  }

  // 2. Bearer token - mobil kullanıcılar için
  const authHeader = req.headers.get('authorization');
  const token = authHeader?.startsWith('Bearer ')
    ? authHeader.slice(7)
    : null;

  console.log('MOBILE AUTH HEADER EXISTS:', !!authHeader);
  console.log('MOBILE TOKEN EXISTS:', !!token);

  if (token) {
    try {
      const decoded = jwt.verify(token, process.env.JWT_SECRET!) as {
        userId?: string;
        sub?: string;
        id?: string;
      };

      console.log('MOBILE TOKEN DECODED:', decoded);

      return decoded.userId ?? decoded.sub ?? decoded.id ?? null;
    } catch (error) {
      console.log('MOBILE TOKEN VERIFY ERROR:', error);
      return null;
    }
  }

  return null;
}

export async function POST(req: NextRequest) {
  try {
    const userId = await getUserId(req);

    console.log('RESOLVED USER ID:', userId);

    if (!userId) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const formData = await req.formData();

    const image = formData.get('image') as File | null;
    const age = formData.get('age');
    const sex = formData.get('sex');
    const bmi = formData.get('bmi');
    const diabetes = formData.get('diabetes') ?? '0';
    const smoker = formData.get('smoker') ?? '0';
    const surgeryDate = formData.get('surgery_date');

    console.log('FORM DATA DEBUG:', {
      imageExists: !!image,
      imageName: image?.name ?? null,
      imageType: image?.type ?? null,
      imageSize: image?.size ?? null,
      age,
      sex,
      bmi,
      height: formData.get('height'),
      weight: formData.get('weight'),
      diabetes,
      smoker,
      surgeryDate,
    });

    if (!image || !age || !sex || !bmi) {
      return NextResponse.json(
        { error: 'image, age, sex ve bmi zorunlu' },
        { status: 400 },
      );
    }

    const pythonForm = new FormData();

    pythonForm.append('image', image);
    pythonForm.append('age', String(age));
    pythonForm.append('sex', String(sex));
    pythonForm.append('bmi', String(bmi));
    pythonForm.append('diabetes', String(diabetes));
    pythonForm.append('smoker', String(smoker));

    console.log('SENDING TO PYTHON:', {
      url: 'http://127.0.0.1:8000/predict',
      age: String(age),
      sex: String(sex),
      bmi: String(bmi),
      diabetes: String(diabetes),
      smoker: String(smoker),
    });

    const response = await fetch('http://127.0.0.1:8000/predict', {
      method: 'POST',
      body: pythonForm,
      cache: 'no-store',
    });

    const text = await response.text();

    let data: any;

    try {
      data = JSON.parse(text);
    } catch {
      data = { raw: text };
    }

    console.log('PYTHON STATUS:', response.status);
    console.log('PYTHON DATA:', data);
    console.log('OVERLAY DEBUG:', {
      overlayBase64Exists: !!data.overlay_base64,
      overlayBase64Length: data.overlay_base64?.length ?? 0,
      heatmapBase64Exists: !!data.heatmap_base64,
      heatmapBase64Length: data.heatmap_base64?.length ?? 0,
      overlayPath: data.overlay_path ?? null,
      heatmapPath: data.heatmap_path ?? null,
    });

    if (!response.ok) {
      return NextResponse.json(
        {
          error:
            data?.detail || data?.error || data?.raw || 'Python servis hatası',
        },
        { status: response.status },
      );
    }

    const predictedKl = Number(data.predicted_kl ?? 0);
    const recoveryDays = Number(data.recovery_days ?? 0);

    const prediction = await prisma.prediction.create({
      data: {
        userId,
        score: Math.round((1 - predictedKl / 4) * 100),
        durationMin: Math.round((recoveryDays * 0.8) / 7),
        durationMax: Math.round((recoveryDays * 1.2) / 7),
        confidence: data.confidence ?? 0.8,
        surgeryDate: surgeryDate ? new Date(String(surgeryDate)) : null,
        overlayBase64: data.overlay_base64 ?? null,
        heatmapBase64: data.heatmap_base64 ?? null,
        overlayPath: data.overlay_path ?? null,
        heatmapPath: data.heatmap_path ?? null,
      },
    });

    return NextResponse.json({
      predicted_kl: predictedKl,
      recovery_days: recoveryDays,
      heatmap_path: data.heatmap_path,
      overlay_path: data.overlay_path,
      heatmap_base64: data.heatmap_base64,
      overlay_base64: data.overlay_base64,
      durationMin: Math.round((recoveryDays * 0.8) / 7),
      durationMax: Math.round((recoveryDays * 1.2) / 7),
      confidence: data.confidence ?? 0.8,
      id: prediction.id,
    });
  } catch (error) {
    console.log('PREDICT ROUTE ERROR:', error);

    return NextResponse.json(
      {
        error: 'Prediction işlemi sırasında beklenmeyen bir hata oluştu.',
      },
      { status: 500 },
    );
  }
}