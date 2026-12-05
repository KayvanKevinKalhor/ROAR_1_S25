"""Standalone ROAR entry. In the handoff bundle this is named submission.py."""

import json
import os
from pathlib import Path

from preview_controller import PreviewController, PreviewSettings, open_drive_path

DATA = Path(__file__).resolve().parent / "data"


class RoarCompetitionSolution:
    def __init__(self, maneuverable_waypoints, vehicle, camera_sensor=None,
                 location_sensor=None, velocity_sensor=None, rpy_sensor=None,
                 occupancy_map_sensor=None, collision_sensor=None):
        self.vehicle = vehicle
        self.location_sensor = location_sensor
        self.velocity_sensor = velocity_sensor
        self.rpy_sensor = rpy_sensor
        self.previous_location = None

    async def initialize(self):
        map_path = Path(os.environ.get("ROAR_PREVIEW_MAP", DATA / "Monza.xodr"))
        settings_path = Path(os.environ.get("ROAR_PREVIEW_SETTINGS", DATA / "preview_settings.json"))
        track, _ = open_drive_path(map_path)
        settings = PreviewSettings(**json.loads(settings_path.read_text(encoding="utf-8")))
        self.controller = PreviewController(track.points, settings)

    async def step(self):
        location = self.location_sensor.get_last_gym_observation()
        if self.previous_location is not None:
            dx, dy = location[:2] - self.previous_location
            if dx * dx + dy * dy > 16.0**2:
                # The official runner teleports the car back after a major hit.
                self.controller.index = None
        self.previous_location = location[:2].copy()
        action = self.controller.action(
            location, self.velocity_sensor.get_last_gym_observation(),
            self.rpy_sensor.get_last_gym_observation()[2],
        )
        await self.vehicle.apply_action(action)
        return action
