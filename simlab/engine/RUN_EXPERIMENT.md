# Offline experiment runner
From repository root: python -m simlab.engine.experiment simlab/datasets/example_experiment.json --out experiment.json
The JSON report preserves input assumptions and ranked candidates. Empty candidates mean no legal return was found on the sampled grid, not proof of impossibility.
sensitivity.py sweeps material parameters. reachability.py checks position and linear velocity against a bounded serial chain; it does not check racket orientation, torque, balance, timing or full-body feasibility.
