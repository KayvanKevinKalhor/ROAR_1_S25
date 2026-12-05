"""Optional position/velocity-only controller shared by ROAR and the headless benchmark."""

from dataclasses import dataclass
import math
from xml.etree import ElementTree

import numpy as np


@dataclass(frozen=True)
class PreviewSettings:
    lateral_mps2: float = 16.0
    brake_mps2: float = 13.0
    lookahead_seconds: float = 0.38
    steering_gain: float = 3.3
    apex_offset_m: float = 0.0
    max_speed_mps: float = 71.5
    sector_offsets_m: tuple = ()
    sector_grip_scales: tuple = ()
    brake_preview_seconds: float = 0.18
    speed_feedback_gain: float = 3.0

    def __post_init__(self):
        # JSON settings deserialize sequences as lists; the search hashes settings.
        for field in ("sector_offsets_m", "sector_grip_scales"):
            values = tuple(getattr(self, field))
            if values and len(values) != 8:
                raise ValueError(f"{field} must contain eight values")
            object.__setattr__(self, field, values)


class ClosedPath:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float)[:, :2]
        self.edges = np.roll(self.points, -1, axis=0) - self.points
        self.lengths = np.linalg.norm(self.edges, axis=1)
        if len(self.points) < 3 or not np.all(np.isfinite(self.lengths)) or np.any(self.lengths < 1e-8):
            raise ValueError("A closed path needs three or more distinct consecutive points")
        self.stations = np.r_[0.0, np.cumsum(self.lengths)]
        self.length = float(self.stations[-1])
        self.units = self.edges / self.lengths[:, None]
        self.local_indices = np.arange(-8, 22)

    def at(self, distance):
        distance = np.asarray(distance) % self.length
        index = np.searchsorted(self.stations, distance, side="right") - 1
        return self.points[index] + self.units[index] * (distance - self.stations[index])[..., None]

    def project(self, point, previous=None):
        if previous is None:
            indices = np.arange(len(self.points))
        else:
            indices = (previous + self.local_indices) % len(self.points)
        diff = point[:2] - self.points[indices]
        along = np.clip(np.einsum("ij,ij->i", diff, self.units[indices]), 0, self.lengths[indices])
        error = diff - along[:, None] * self.units[indices]
        square = np.einsum("ij,ij->i", error, error)
        nearest = int(np.argmin(square))
        index = int(indices[nearest])
        return index, self.stations[index] + along[nearest], math.sqrt(square[nearest])


def open_drive_path(filename):
    """Sample this OpenDRIVE circuit in the same XY frame as the ROAR waypoints."""
    root = ElementTree.parse(filename).getroot()
    roads = {road.get("id"): road for road in root.findall("road")}
    road_id = next(iter(roads))
    visited = set()
    points = []
    width = math.inf
    while road_id not in visited:
        road = roads[road_id]
        visited.add(road_id)
        for segment in road.findall("planView/geometry"):
            x, y, heading, length = (float(segment.get(key)) for key in ("x", "y", "hdg", "length"))
            distance = np.linspace(0.0, length, math.ceil(length / 1.0), endpoint=False)
            if segment.find("line") is not None:
                xy = x + distance * math.cos(heading), y + distance * math.sin(heading)
            elif (arc := segment.find("arc")) is not None:
                k = float(arc.get("curvature"))
                angle = heading + distance * k
                xy = (
                    x + (np.sin(angle) - math.sin(heading)) / k,
                    y + (math.cos(heading) - np.cos(angle)) / k,
                )
            else:
                raise ValueError("Only line and arc geometry are supported")
            points.extend(zip(*xy))
        for side in ("left", "right"):
            lane_width = sum(float(lane.find("width").get("a"))
                             for lane in road.findall(f"./lanes/laneSection/{side}/lane")
                             if lane.get("type") == "driving")
            width = min(width, lane_width)
        road_id = road.find("link/successor").get("elementId")
    if len(visited) != len(roads) or road_id != next(iter(roads)):
        raise ValueError("Expected a single closed circuit")
    return ClosedPath(points), width


def curvature(path, stations, window):
    chord1 = path.at(stations) - path.at(stations - window)
    chord2 = path.at(stations + window) - path.at(stations)
    cross = chord1[:, 0] * chord2[:, 1] - chord1[:, 1] * chord2[:, 0]
    scale = np.linalg.norm(chord1, axis=1) * np.linalg.norm(chord2, axis=1)
    return 2 * cross / np.maximum(scale * np.linalg.norm(chord1 + chord2, axis=1), 1e-8)


def sector_profile(values, fraction, fallback):
    if not values:
        return fallback
    position = (fraction % 1.0) * len(values)
    index = position.astype(int)
    blend = .5 - .5 * np.cos(np.pi * (position - index))
    values = np.asarray(values)
    return values[index] * (1 - blend) + values[(index + 1) % len(values)] * blend


class PreviewController:
    def __init__(self, waypoints, settings):
        self.settings = settings
        reference = ClosedPath(waypoints)
        stations = np.linspace(0.0, reference.length, round(reference.length / 2), endpoint=False)
        tangents = reference.at(stations + 3) - reference.at(stations - 3)
        normals = tangents[:, [1, 0]] * [-1, 1] / np.linalg.norm(tangents, axis=1)[:, None]
        apex = np.tanh(40 * curvature(reference, stations, 24))
        offsets = sector_profile(settings.sector_offsets_m, stations / reference.length, 0.0)
        amplitude = settings.apex_offset_m + offsets
        points = reference.at(stations) + (apex * amplitude)[:, None] * normals
        self.path = ClosedPath(points)
        self.index = None
        bend = np.abs(curvature(self.path, self.path.stations[:-1], 8))
        grip = settings.lateral_mps2 * sector_profile(
            settings.sector_grip_scales, stations / reference.length, 1.0,
        )
        cap = np.minimum(settings.max_speed_mps, np.sqrt(grip / np.maximum(bend, 1e-6)))
        # Backward pass over two copies handles wraparound from a flying lap.
        speed_squared = np.tile(cap**2, 2)
        distance = self.path.lengths
        for i in range(len(speed_squared) - 2, -1, -1):
            j = i % len(cap)
            lateral = max(bend[j] * speed_squared[i + 1], 0.0)
            available = math.sqrt(max(0.12, 1 - (lateral / (settings.lateral_mps2 * 1.2))**2))
            speed_squared[i] = min(speed_squared[i], speed_squared[i + 1] + 2 * settings.brake_mps2 * available * distance[j])
        self.speeds = np.sqrt(np.r_[speed_squared[:len(cap)], speed_squared[0]])

    def action(self, location, velocity, yaw):
        speed = math.hypot(velocity[0], velocity[1])
        self.index, station, _ = self.path.project(location, self.index)
        lookahead = max(7.0, speed * self.settings.lookahead_seconds)
        dx, dy = self.path.at(station + lookahead) - location[:2]
        local_y = math.cos(yaw) * dy - math.sin(yaw) * dx
        pursuit_curvature = 2 * local_y / max(float(dx * dx + dy * dy), 1.0)
        # CARLA positive steering is rightward. ROAR coordinates have positive y to the left.
        steer = -self.settings.steering_gain * math.atan(2.875 * pursuit_curvature)
        steer *= 1 + 0.009 * speed
        target = float(np.interp((station + self.settings.brake_preview_seconds * speed) % self.path.length, self.path.stations, self.speeds))
        requested_acceleration = self.settings.speed_feedback_gain * (target - speed)
        return {
            "throttle": min(1.0, max(0.0, (requested_acceleration + 0.25) / 3.0)),
            "brake": min(1.0, max(0.0, -requested_acceleration / self.settings.brake_mps2)),
            "steer": min(1.0, max(-1.0, steer)),
            "hand_brake": 0,
            "reverse": 0,
            "target_gear": 1,
        }
