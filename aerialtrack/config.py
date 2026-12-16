"""Configuration dataclasses and YAML loading."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional


@dataclass
class TrackerConfig:
    track_high_thresh: float = 0.5   # detections above this take part in the first association
    track_low_thresh: float = 0.1    # detections between low and high take part in the second one
    new_track_thresh: float = 0.6    # minimum score to start a new track
    match_thresh: float = 0.8        # maximum association cost in the first stage
    second_match_thresh: float = 0.5
    unconfirmed_match_thresh: float = 0.7
    track_buffer: int = 30           # frames a lost track is kept alive
    fuse_score: bool = True          # multiply IoU similarity by detection score
    with_reid: bool = False          # use appearance cost inside the association
    proximity_thresh: float = 0.5    # appearance only considered if IoU distance is below this
    appearance_thresh: float = 0.25  # halved cosine distance above this is ignored
    feature_alpha: float = 0.9       # EMA factor for the track appearance feature


@dataclass
class ReIDConfig:
    enabled: bool = False            # gallery based identity recovery
    confirm_frames: int = 5          # frames a new track is observed before an identity is assigned
    sim_thresh: float = 0.8          # minimum cosine similarity to relink to an old identity
    max_gap_frames: int = 900        # an identity can be recovered for this many frames after last seen
    gallery_alpha: float = 0.9       # EMA factor for the stored identity feature
    use_faiss: bool = True


@dataclass
class Config:
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    reid: ReIDConfig = field(default_factory=ReIDConfig)
    detector: Dict[str, Any] = field(default_factory=dict)
    embedder: Dict[str, Any] = field(default_factory=dict)
    classes: List[int] = field(default_factory=list)  # class ids that are tracked (empty = all)


def _build(cls, data: Optional[Dict[str, Any]]):
    data = data or {}
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def config_from_dict(data: Dict[str, Any]) -> Config:
    data = dict(data or {})
    return Config(
        tracker=_build(TrackerConfig, data.get("tracker")),
        reid=_build(ReIDConfig, data.get("reid")),
        detector=dict(data.get("detector") or {}),
        embedder=dict(data.get("embedder") or {}),
        classes=list(data.get("classes") or []),
    )


def load_config(path: str) -> Config:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f) or {})
