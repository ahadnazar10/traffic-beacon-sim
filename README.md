# traffic-beacon-sim (MVP 30%)

This starter kit gives you a working **simulated** pipeline (no real RSUs/sensors):
- SUMO 4-arm junction with a traffic light
- Python TraCI controller that:
  - Generates **vehicle beacons** from SUMO states
  - Builds a **real-time density** map per approach
  - Makes a **5-min ahead** naive prediction
  - Computes **dynamic signal splits** (2-phase) and applies them safely
  - Detects **emergency vehicles** (simulated) and preempts with a simple policy
- CSV logging for KPIs

## Prereqs

- Install **SUMO** and ensure `sumo` / `sumo-gui` and `netconvert` are on PATH
- `python >= 3.9`

## 1) Build the network

From the `sumo/` folder:

```bash
netconvert -n nodes.nod.xml -e edges.edg.xml -x connections.con.xml --tls.guess -o net.net.xml
```

We also provide `tlLogic.add.xml` for explicit TL phases; SUMO will respect it.

## 2) Run the baseline (fixed-time) simulation only

```bash
sumo-gui -c cfg.sumocfg
```

You should see traffic and periodic EVs.

## 3) Run with the **adaptive controller**

In another terminal from repo root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r controller/requirements.txt

# headless
python controller/main.py --sumo sumo --config sumo/cfg.sumocfg

# with GUI
python controller/main.py --sumo sumo-gui --config sumo/cfg.sumocfg
```

KPIs and logs will be written to `logs/`.

## 4) What works now (≈30%)

- End-to-end loop: beacons → density → short-term prediction → signal plan → apply via TraCI
- Emergency preemption for EVs moving W→E
- Safety constraints: min green, amber, all-red preserved

## 5) Next modules (after this runs)

- Replace naive prediction with ARIMA/LSTM
- Corridor offsets / progression
- Pedestrian safety module (LPI, min-walk, clearance extension)
- Uncertainty-aware planning
- RL optimizer (PPO) as optional policy

Happy simulating!