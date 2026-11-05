from typing import List, Optional, Any, Dict
from pydantic import BaseModel

class RegionDetail(BaseModel):
    region_id: int
    bbox_xyxy: List[float]
    eligible: bool
    status: str
    decision: Optional[str] = None
    yolo_label: Optional[str] = None
    yolo_confidence: Optional[float] = None
    resnet_label: Optional[str] = None
    resnet_confidence: Optional[float] = None
    deepknn_score: Optional[float] = None
    deepknn_threshold: Optional[float] = None
    agreement: Optional[bool] = None
    sufficient_support: Optional[bool] = None
    final_diagnosis: Optional[str] = None
    quality_status: Optional[str] = None
    quality_metrics: Optional[Dict[str, Any]] = None

class PredictionResponse(BaseModel):
    branch: str
    num_regions_found: int
    num_eligible_regions: int
    num_sufficient_support: int
    accepted_count: int
    review_count: int
    inference_seconds: float
    overall_status: str
    final_diagnosis: Optional[str] = None
    regions: Optional[List[RegionDetail]] = None
    whole_image: Optional[Dict[str, Any]] = None
    status_counts: Optional[Dict[str, int]] = None

class HealthResponse(BaseModel):
    status: str
    device: str
    version: str
    yolo_conf: float
    region_threshold: float
    whole_threshold: float
