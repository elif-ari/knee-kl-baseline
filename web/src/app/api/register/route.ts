import { NextRequest, NextResponse } from 'next/server';
import { prisma } from '@/lib/db';
import bcrypt from 'bcryptjs';
import { z } from 'zod';

const registerSchema = z.object({
  name: z.string().min(2, 'İsim en az 2 karakter olmalı'),
  email: z.string().email('Geçerli bir email girin'),
  password: z
    .string()
    .min(8, 'Şifre en az 8 karakter olmalı')
    .regex(/[A-ZÇĞİÖŞÜ]/, 'En az bir büyük harf içermeli')
    .regex(/[a-zçğıöşü]/, 'En az bir küçük harf içermeli')
    .regex(/[0-9]/, 'En az bir rakam içermeli'),

  // Mobil bazen number, bazen string gönderebilir.
  age: z.coerce.number().int().min(1).max(120).optional(),

  // Mobil eski haliyle birthDate gönderebilir.
  birthDate: z.string().optional(),

  gender: z.string().optional(),
});

function calculateAgeFromBirthDate(birthDate: string) {
  const birth = new Date(birthDate);

  if (Number.isNaN(birth.getTime())) {
    return null;
  }

  const today = new Date();

  let age = today.getFullYear() - birth.getFullYear();
  const monthDiff = today.getMonth() - birth.getMonth();

  if (
    monthDiff < 0 ||
    (monthDiff === 0 && today.getDate() < birth.getDate())
  ) {
    age -= 1;
  }

  if (age < 1 || age > 120) {
    return null;
  }

  return age;
}

function normalizeGender(gender?: string) {
  if (!gender) return null;

  const value = gender.trim().toLowerCase();

  if (value === 'male' || value === 'erkek') {
    return 'male';
  }

  if (value === 'female' || value === 'kadın' || value === 'kadin') {
    return 'female';
  }

  return gender;
}

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();

    console.log('REGISTER BODY:', body);

    const result = registerSchema.safeParse(body);

    if (!result.success) {
      const message = result.error.issues[0]?.message ?? 'Geçersiz kayıt bilgisi';

      console.log('REGISTER VALIDATION ERROR:', result.error.issues);

      return NextResponse.json({ error: message }, { status: 400 });
    }

    const { name, email, password, age, birthDate, gender } = result.data;

    const existing = await prisma.user.findUnique({
      where: {
        email: email.trim().toLowerCase(),
      },
    });

    if (existing) {
      return NextResponse.json(
        { error: 'Bu email zaten kayıtlı' },
        { status: 400 },
      );
    }

    const finalAge =
      age ?? (birthDate ? calculateAgeFromBirthDate(birthDate) : null);

    const finalGender = normalizeGender(gender);

    console.log('REGISTER NORMALIZED:', {
      name,
      email,
      age,
      birthDate,
      finalAge,
      gender,
      finalGender,
    });
    const hashed = await bcrypt.hash(password, 10);

    const createdUser = await prisma.user.create({
      data: {
        name: name.trim(),
        email: email.trim().toLowerCase(),
        password: hashed,
        age: finalAge ?? null,
        gender: finalGender ?? null,
      },
      select: {
        id: true,
        email: true,
        age: true,
        gender: true,
      },
    });

    console.log('REGISTER CREATED USER:', createdUser);
    return NextResponse.json({ success: true });
  } catch (err) {
    console.error('Register error:', err);

    return NextResponse.json({ error: 'Sunucu hatası' }, { status: 500 });
  }
}