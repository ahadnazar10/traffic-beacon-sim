# controller/density.py
from collections import defaultdict

class DensityEstimator:
    
    def __init__(self, approach_edges=None, near_m=60.0, queue_speed=0.5):
        self.approach_edges = approach_edges or ["N_to_C","S_to_C","E_to_C","W_to_C"]
        self.near_m = near_m
        self.queue_speed = queue_speed

        
        self.weight_map = {
            "car_calm": 1,
            "car_normal": 1,
            "car_aggressive": 1,
            "ev": 1,
            "truck": 3,
            "bus": 3,
            "motorcycle": 0.5
        }

    def update(self, beacons):
        vehs_by_edge = defaultdict(list)
        for b in beacons:
            e = b["edge_id"]
            if e in self.approach_edges and b.get("lane_len") is not None and b.get("lane_pos") is not None:
                dist_to_stop = b["lane_len"] - b["lane_pos"]
                if dist_to_stop <= self.near_m:
                    vehs_by_edge[e].append(b)

        dens_map, queues = {}, {}
        for e, lst in vehs_by_edge.items():
            q = sum(1 for v in lst if v["speed_mps"] <= self.queue_speed)
            queues[e] = q

          
            weighted_sum = sum(self.weight_map.get(v.get("type_id", "car_normal"), 1) for v in lst)
            dens_map[e.split("_")[0]] = round(weighted_sum / max(1.0, self.near_m), 3)

        
        for d in ("N","S","E","W"):
            dens_map.setdefault(d, 0.0)
            queues.setdefault(f"{d}_to_C", 0)

        return dens_map, queues
