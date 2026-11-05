from model.schemas import HealthResponse

class HealthController:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def get_status(self) -> HealthResponse:
        status_data = self.pipeline.status()
        return HealthResponse(
            status="healthy",
            device=status_data.get("device", "cpu"),
            version=status_data.get("version", "13.9"),
            yolo_conf=status_data.get("yolo_conf", 0.55),
            region_threshold=status_data.get("region_threshold", -0.2614),
            whole_threshold=status_data.get("whole_threshold", -0.2985)
        )
