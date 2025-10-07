from pydantic import BaseModel

class Thresholds(BaseModel):
    quality_min: float = 0.3
    face_match_min: float = 0.4
    hologram_min_changes: int = 3

# In echter App ggf. aus .env / DB laden
thresholds = Thresholds()