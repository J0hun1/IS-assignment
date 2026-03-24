# Intelligent Systems Assignment Demos

This repository contains 2 visual Python examples for each topic:

1. Genetic Algorithm (GA)
2. Markov Decision Process (MDP)
3. Particle Swarm Optimization (PSO)

## Files

- `genetic-algorithm.py` - GA string matching demo
- `genetic-algorithm2.py` - GA function optimization demo
- `markov-decision-process.py` - MDP value iteration in gridworld
- `markov-decision-process2.py` - MDP machine maintenance policy
- `particle-swarm-optimization.py` - PSO on sphere function
- `particle-swarm-optimization2.py` - PSO navigation-style demo

## Setup

Your `.venv` already exists. If needed:

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run examples

```bash
python genetic-algorithm.py
python genetic-algorithm2.py
python markov-decision-process.py
python markov-decision-process2.py
python particle-swarm-optimization.py
python particle-swarm-optimization2.py
```

If `python` is not available on Linux, use:

```bash
python3 <filename>.py
```
