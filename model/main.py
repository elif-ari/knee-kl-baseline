from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import shutil
from pathlib import Path
import base64
from api_service import run_pipeline

app = FastAPI()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


def encode_image_to_base64(path_value: str | None):
    if not path_value:
        return None

    path = Path(path_value)
    if not path.exists():
        return None

    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@app.get("/")
def root():
    return {"message": "API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    age: int = Form(...),
    sex: int = Form(...),
    bmi: float = Form(...),
    diabetes: int = Form(0),
    smoker: int = Form(0),
):
    try:
        file_path = UPLOAD_DIR / image.filename

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        result = run_pipeline(
            image_path=str(file_path),
            age=age,
            sex=sex,
            bmi=bmi,
            diabetes=diabetes,
            smoker=smoker,
        )

        heatmap_path = result.get("heatmap_path")
        overlay_path = result.get("overlay_path")

        result["heatmap_base64"] = encode_image_to_base64(heatmap_path)
        result["overlay_base64"] = encode_image_to_base64(overlay_path)

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))