from pathlib import Path
from src.full_pipeline_predict import (
    predict_kl_from_image,
    build_recovery_input,
    predict_recovery_days,
    RUNS_DIR,
    BASE_DIR
)

def run_pipeline(
    image_path: str,
    age: int,
    sex: int,
    bmi: float,
    diabetes: int = 0,
    smoker: int = 0,
    ordinal_weights: str = None,
    recovery_model: str = None,
):
    image_path = Path(image_path)

    if ordinal_weights is None:
        ordinal_weights = RUNS_DIR / "best_model_seed62_kaggle.pt"
    else:
        ordinal_weights = Path(ordinal_weights)

    if recovery_model is None:
        recovery_model = RUNS_DIR / "rf_recovery.joblib"
    else:
        recovery_model = Path(recovery_model)

    # 1) Image -> KL + Grad-CAM
    kl_result = predict_kl_from_image(image_path, ordinal_weights)

    predicted_kl = kl_result["predicted_kl"]
    class_probs = kl_result["class_probs"]

    # 2) Recovery input
    recovery_row = build_recovery_input(
        age=age,
        sex=sex,
        bmi=bmi,
        diabetes=diabetes,
        smoker=smoker,
        predicted_kl=predicted_kl,
        class_probs=class_probs,
    )

    # 3) Recovery prediction
    recovery_days, _ = predict_recovery_days(
        recovery_model,
        recovery_row,
    )

    return {
        "predicted_kl": predicted_kl,
        "recovery_days": round(recovery_days, 1),
        "heatmap_path": kl_result["heatmap_path"],
        "overlay_path": kl_result["overlay_path"],
    }