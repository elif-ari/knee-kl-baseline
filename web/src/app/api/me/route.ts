import { NextRequest, NextResponse } from 'next/server';
import jwt from 'jsonwebtoken';

import { auth } from '@/auth';
import { prisma } from '@/lib/db';

async function getUserId(req: NextRequest): Promise<string | null> {
    // 1. Web kullanıcıları için NextAuth session kontrolü
    const session = await auth();

    if (session?.user?.email) {
        const user = await prisma.user.findUnique({
            where: { email: session.user.email },
            select: { id: true },
        });

        return user?.id ?? null;
    }

    // 2. Mobil kullanıcılar için Bearer token kontrolü
    const authHeader = req.headers.get('authorization');
    const token = authHeader?.startsWith('Bearer ')
        ? authHeader.slice(7)
        : null;

    if (!token) {
        return null;
    }

    try {
        const decoded = jwt.verify(token, process.env.JWT_SECRET!) as {
            userId?: string;
            sub?: string;
            id?: string;
        };

        return decoded.userId ?? decoded.sub ?? decoded.id ?? null;
    } catch {
        return null;
    }
}

export async function GET(req: NextRequest) {
    try {
        const userId = await getUserId(req);

        if (!userId) {
            return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
        }

        const user = await prisma.user.findUnique({
            where: { id: userId },
            select: {
                id: true,
                name: true,
                email: true,
                age: true,
                gender: true,
            },
        });

        if (!user) {
            return NextResponse.json(
                { error: 'Kullanıcı bulunamadı.' },
                { status: 404 },
            );
        }

        return NextResponse.json({
            id: user.id,
            name: user.name,
            email: user.email,
            age: user.age,
            gender: user.gender,
        });
    } catch (error) {
        console.log('GET /api/me ERROR:', error);

        return NextResponse.json(
            { error: 'Profil bilgileri alınamadı.' },
            { status: 500 },
        );
    }
}