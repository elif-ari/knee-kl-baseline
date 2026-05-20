import { NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/db";
import { auth } from "@/auth";
import jwt from "jsonwebtoken";

async function getUserId(req: NextRequest): Promise<string | null> {
    const session = await auth();

    if (session?.user?.email) {
        const user = await prisma.user.findUnique({
            where: { email: session.user.email },
            select: { id: true },
        });

        return user?.id ?? null;
    }

    const authHeader = req.headers.get("authorization");
    const token = authHeader?.startsWith("Bearer ")
        ? authHeader.slice(7)
        : null;

    if (token) {
        try {
            const decoded = jwt.verify(token, process.env.JWT_SECRET!) as {
                userId: string;
            };

            return decoded.userId;
        } catch {
            return null;
        }
    }

    return null;
}

export async function GET(
    req: NextRequest,
    { params }: { params: Promise<{ id: string }> },
) {
    const userId = await getUserId(req);

    if (!userId) {
        return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const { id } = await params;

    const prediction = await prisma.prediction.findFirst({
        where: {
            id,
            userId,
        },
        select: {
            id: true,
            durationMin: true,
            durationMax: true,
            confidence: true,
            overlayBase64: true,
            heatmapBase64: true,
            overlayPath: true,
            heatmapPath: true,
            createdAt: true,
        },
    });

    if (!prediction) {
        return NextResponse.json(
            { error: "Tahmin kaydı bulunamadı" },
            { status: 404 },
        );
    }

    return NextResponse.json(prediction);
}