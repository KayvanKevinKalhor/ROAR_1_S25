# Monza time-trial candidate

Use this branch with your existing ROAR_PY and Berkeley Monza installation. The standard runner loads the tuned controller directly.

Start Berkeley's Monza simulator, activate your usual ROAR Python environment, and run:

```powershell
python competition_code/validate_monza_candidate.py --runs 3
```

This uses the competition runner and writes `monza-validation.json` with finish times and recorded collision impulses. For one visual run, launch `python competition_code/competition_runner.py`.

The configuration ran 382.70 seconds over three nominal laps in the headless model and finished all 35 stress scenarios without crossing the modeled border. Results are in [monza_headless_benchmark.json](competition_code/data/monza_headless_benchmark.json). Real CARLA timing and wall clearance remain unverified.
