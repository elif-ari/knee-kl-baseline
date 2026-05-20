const AI_API_URL = process.env.AI_API_URL ?? "http://localhost:8000";

export interface AIPredictionInput {
  age: number;
  gender: string;
  height: number;
  weight: number;
  bmi: number;
  surgeryDate: string;
  xrayBase64?: string;
}

export interface AIPredictionOutput {
  score: number;
  durationMin: number;
  durationMax: number;
  confidence: number;
  factors: Record<string, number>;
}

export async function fetchAIPrediction(
  input: AIPredictionInput,
): Promise<AIPredictionOutput> {
  const res = await fetch(`${AI_API_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });

  if (!res.ok) {
    throw new Error(`AI model hatası: ${res.status}`);
  }

  return res.json();
}
