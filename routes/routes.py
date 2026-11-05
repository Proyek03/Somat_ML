from fastapi import APIRouter, UploadFile, File, Form
from controller import PredictionController, HealthController

def init_router(pipeline) -> APIRouter:
    router = APIRouter()

    pred_ctrl = PredictionController(pipeline)
    health_ctrl = HealthController(pipeline)

    @router.get("/", tags=["Health"])
    @router.get("/health", tags=["Health"])
    def get_health():
        return health_ctrl.get_status()

    @router.post("/predict", tags=["Prediction"])
    async def predict_image(file: UploadFile = File(...)):
        return await pred_ctrl.predict(file)

    @router.post("/explain-region", tags=["Explainability"])
    async def explain_region_endpoint(file: UploadFile = File(...), region_number: int = Form(...)):
        return await pred_ctrl.explain_region(file, region_number)

    return router
