from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TriageUpdateRequest(BaseModel):
    triage_status: str = Field(
        ...,
        pattern="^(Pending Triage|Team Dispatched|Needs Structural Eval|Cleared)$",
    )


class SampleAssessRequest(BaseModel):
    sample_id: str
    name: Optional[str] = None
    disaster_type: Optional[str] = None
    location_name: Optional[str] = None
    center_lat: Optional[float] = None
    center_lon: Optional[float] = None


class BuildingOut(BaseModel):
    id: Optional[int] = None
    assessment_id: str
    building_code: str
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int
    polygon: List[List[int]]
    geo_polygon: List[List[float]]
    centroid_lat: float
    centroid_lon: float
    area_px: float
    estimated_area_m2: float
    damage_class: str
    confidence: float
    class_probs: Dict[str, float]
    change_metrics: Dict[str, float]
    priority_score: float
    priority_tier: str
    recommended_action: str
    zone_name: str
    triage_status: str


class AssessmentSummary(BaseModel):
    id: str
    name: str
    disaster_type: str
    location_name: str
    center_lat: float
    center_lon: float
    created_at: str
    pre_image_url: str
    post_image_url: str
    annotated_image_url: str
    heatmap_image_url: str
    image_width: int
    image_height: int
    model_name: str
    model_mode: str
    is_trained_model: bool
    model_disclaimer: str
    total_buildings: int
    no_damage_count: int
    minor_damage_count: int
    major_damage_count: int
    destroyed_count: int
    mean_confidence: float
    overall_severity_score: float
    alignment_score: float
    summary: Dict[str, Any]


class AssessmentDetail(AssessmentSummary):
    buildings: List[BuildingOut]
