"""Turn tracks into security events: zone entry, loitering, stationary vehicle, new identity.

Events are what the vision language model cascade listens to (see vlm.py): the expensive model is
asked about a scene only when something worth asking about has happened.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .privacy import point_in_polygon


@dataclass
class Event:
    frame: int
    kind: str          # new_identity, zone_entry, loitering, vehicle_stationary
    gid: int
    zone: Optional[str] = None


class EventEngine:
    def __init__(self, zones: Dict[str, np.ndarray], fps: float = 30.0, loiter_s: float = 10.0,
                 stationary_s: float = 20.0, stationary_px: float = 8.0,
                 person_classes: Sequence[int] = (0, 1), vehicle_classes: Sequence[int] = (3, 4, 5, 8)):
        self.zones, self.fps = zones, fps
        self.loiter_frames = int(loiter_s * fps)
        self.stationary_frames = int(stationary_s * fps)
        self.stationary_px = stationary_px
        self.person_classes, self.vehicle_classes = set(person_classes), set(vehicle_classes)
        self._seen: set = set()
        self._in_zone: Dict[Tuple[int, str], int] = {}     # (gid, zone) -> first frame inside
        self._loitered: set = set()
        self._anchor: Dict[int, Tuple[float, float, int]] = {}  # gid -> (x, y, frame since)
        self._stationary_fired: set = set()

    def update(self, frame: int, rows: Sequence[Tuple[int, float, float, float, float, int]]) -> List[Event]:
        """rows: (gid, x1, y1, x2, y2, cls) for the current frame."""
        events: List[Event] = []
        present = set()
        for gid, x1, y1, x2, y2, cls in rows:
            gid, cls = int(gid), int(cls)
            present.add(gid)
            if gid not in self._seen:
                self._seen.add(gid)
                events.append(Event(frame, "new_identity", gid))
            foot = ((x1 + x2) / 2.0, y2)
            if cls in self.person_classes:
                for name, poly in self.zones.items():
                    key = (gid, name)
                    inside = point_in_polygon(foot, poly)
                    if inside and key not in self._in_zone:
                        self._in_zone[key] = frame
                        events.append(Event(frame, "zone_entry", gid, name))
                    elif not inside and key in self._in_zone:
                        del self._in_zone[key]
                        self._loitered.discard(key)
                    if inside and key in self._in_zone and key not in self._loitered and frame - self._in_zone[key] >= self.loiter_frames:
                        self._loitered.add(key)
                        events.append(Event(frame, "loitering", gid, name))
            elif cls in self.vehicle_classes:
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                a = self._anchor.get(gid)
                if a is None or np.hypot(cx - a[0], cy - a[1]) > self.stationary_px:
                    self._anchor[gid] = (cx, cy, frame)
                    self._stationary_fired.discard(gid)
                elif gid not in self._stationary_fired and frame - a[2] >= self.stationary_frames:
                    self._stationary_fired.add(gid)
                    events.append(Event(frame, "vehicle_stationary", gid))
        for key in [k for k in self._in_zone if k[0] not in present]:
            pass  # keep zone state while an identity is briefly lost
        return events
