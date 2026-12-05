"""Run three-lap CARLA trials and fail if any collision impulse is reported."""

import argparse
import asyncio
import json
import math
from pathlib import Path

from monza_candidate import RoarCompetitionSolution
from competition_runner import evaluate_solution
import carla
import roar_py_carla


async def main(args):
    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    instance = roar_py_carla.RoarPyCarlaInstance(client)
    world = instance.world
    world.set_control_steps(0.05, 0.005)
    world.set_asynchronous(False)
    results = []
    for attempt in range(1, args.runs + 1):
        impulses = []
        last_observation = None

        def build(waypoints, vehicle, camera, location, velocity, rpy, occupancy, collision):
            read_collision = collision.get_last_observation

            def record_collision():
                nonlocal last_observation
                observation = read_collision()
                if observation is not None and observation is not last_observation:
                    last_observation = observation
                    impulse = math.hypot(*observation.impulse_normal)
                    if impulse > 0.0:
                        impulses.append(impulse)
                return observation

            collision.get_last_observation = record_collision
            return RoarCompetitionSolution(
                waypoints, vehicle, camera, location, velocity, rpy, occupancy, collision
            )

        race = await evaluate_solution(world, build, max_seconds=args.timeout, enable_visualization=False)
        result = {
            "run": attempt,
            "completed_three_laps": race is not None,
            "elapsed_sim_seconds": race["elapsed_time"] if race is not None else None,
            "collision_observations": len(impulses),
            "max_impulse_ns": max(impulses, default=0.0),
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return int(any(not r["completed_three_laps"] or r["collision_observations"] for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=500.0, help="Per-run limit in simulation seconds")
    parser.add_argument("--output", type=Path, default=Path("monza-validation.json"))
    options = parser.parse_args()
    if options.runs < 1 or options.timeout <= 0:
        parser.error("Use at least one run and a positive timeout")
    raise SystemExit(asyncio.run(main(options)))
