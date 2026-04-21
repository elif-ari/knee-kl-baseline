<<<<<<< HEAD
This is a [Next.js](https://nextjs.org) project bootstrapped with [`create-next-app`](https://nextjs.org/docs/app/api-reference/cli/create-next-app).

## Getting Started

First, run the development server:

```bash
npm run dev
# or
yarn dev
# or
pnpm dev
# or
bun dev
```

Open [http://localhost:3000](http://localhost:3000) with your browser to see the result.

You can start editing the page by modifying `app/page.tsx`. The page auto-updates as you edit the file.

This project uses [`next/font`](https://nextjs.org/docs/app/building-your-application/optimizing/fonts) to automatically optimize and load [Geist](https://vercel.com/font), a new font family for Vercel.

## Learn More

To learn more about Next.js, take a look at the following resources:

- [Next.js Documentation](https://nextjs.org/docs) - learn about Next.js features and API.
- [Learn Next.js](https://nextjs.org/learn) - an interactive Next.js tutorial.

You can check out [the Next.js GitHub repository](https://github.com/vercel/next.js) - your feedback and contributions are welcome!

## Deploy on Vercel

The easiest way to deploy your Next.js app is to use the [Vercel Platform](https://vercel.com/new?utm_medium=default-template&filter=next.js&utm_source=create-next-app&utm_campaign=create-next-app-readme) from the creators of Next.js.

Check out our [Next.js deployment documentation](https://nextjs.org/docs/app/building-your-application/deploying) for more details.
=======
# OSAIL KL Baseline (Knee X-ray)

Baseline pipeline for KL grading (0-4) using PyTorch + EfficientNet.# knee-kl-baseline

Knee KL grade prediction project with training and inference scripts.

## Project structure
- `src/` scripts (splits, dataset test, baseline training)
- `data/` (ignored) labeled/unlabeled images + generated CSVs (not committed)
- `runs/` (ignored) saved models

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

Final Model Results
Problem Definition

This project predicts Kellgren–Lawrence (KL) grade (0–4) from knee X-ray images.
Since KL grades are ordered, the problem was modeled as an ordinal classification task rather than standard multiclass classification.

Model Architecture
Final Model: Ordinal CNN

Backbone: EfficientNet-B0 (pretrained)

Output: 4 ordinal logits (y>0, y>1, y>2, y>3)

Loss: BCEWithLogitsLoss

Optimizer: AdamW (with weight decay)

LR Scheduler: ReduceLROnPlateau

Early Stopping: patience = 3

Class imbalance handled using WeightedRandomSampler

Threshold tuning performed on validation set

Final Test Performance
Metric	Value
Accuracy	0.6961
Macro F1	0.6517

After threshold tuning, the model shows:

Strong performance on KL3 and KL4

Errors mostly occur between neighboring KL grades

No extreme misclassifications (e.g., KL0 → KL4)

This behavior is consistent with the ordinal nature of the problem.

Baseline Comparison
Model	Accuracy	Macro F1
CNN Embeddings + XGBoost	~0.49	~0.43
Ordinal CNN (Final)	~0.70	~0.65

Using an ordinal modeling approach significantly improved performance compared to the embedding + XGBoost baseline.

Next Steps

Fine-tune deeper EfficientNet layers

Add Quadratic Weighted Kappa metric

Integrate clinical/tabular features (hybrid model)

Explore regression-based KL severity prediction
>>>>>>> 55a138c603172ea85af037ac129d28168e6c4ce7
