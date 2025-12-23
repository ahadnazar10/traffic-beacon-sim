import argparse, os, sys, csv, time
from secure_v2i import encrypt_beacon, decrypt_beacon



def build_sumo_cmd(sumo_bin, cfg_path):
    return [sumo_bin, "-c", cfg_path, "--start", "--quit-on-end"]

def setup_traci(sumo_bin, cfg_path):
    import traci
    traci.start(build_sumo_cmd(sumo_bin, cfg_path))
    return traci


from density import DensityEstimator   # should count vehicles per inbound edge near stop line
from predict import Predictor          # kept for API completeness
from optimize import Optimizer         # not used for timing (we compute here)


def ensure_dirs(): os.makedirs("logs", exist_ok=True)
def _edge(lane): return lane.rsplit("_", 1)[0] if "_" in lane else lane

def write_row(writer, row, header_written):
    if not header_written[0]:
        writer.writeheader(); header_written[0] = True
    writer.writerow(row)

def classify_links(traci, tls_id):
    """
    Map incoming approach edges -> controlled link indices.
    Expected inbound ids: N_to_C, S_to_C, E_to_C, W_to_C
    """
    links = traci.trafficlight.getControlledLinks(tls_id)
    mapping = { "N_to_C": [], "S_to_C": [], "E_to_C": [], "W_to_C": [] }
    for i, entry in enumerate(links):
        inc = _edge(entry[0][0])
        if inc in mapping:
            mapping[inc].append(i)
    return mapping, len(links)

def make_state(nlinks, active_lanes, lane_map, char="G"):
    """Build TL state: only active_lanes green, all others red."""
    s = ["r"] * nlinks
    for lane in active_lanes:
        for idx in lane_map.get(lane, []):
            s[idx] = char
    return "".join(s)

def normalize(d):
    """Normalize a dict of values to [0,1] relative to max value."""
    if not d: return {}
    m = max(d.values())
    if m == 0: return {k:0.0 for k in d}
    return {k: v/m for k, v in d.items()}

# === Decision / fairness ===
def score_lanes(queues, avg_wait, time_since_green, arrivals_rate, predictions,
                lanes, weights, major_axis=None, major_bias=0.0):
    wQ, wW, wT, wA, wP = weights
    nQ = normalize({k: queues.get(k, 0) for k in lanes})
    nW = normalize({k: avg_wait.get(k, 0.0) for k in lanes})
    nT = normalize({k: time_since_green.get(k, 0.0) for k in lanes})
    nA = normalize({k: max(0.0, arrivals_rate.get(k, 0.0)) for k in lanes})
    
    # Normalize predictions (map N/S/E/W to lane IDs)
    # predictions keys are "N", "S", "E", "W"
    # lanes are "N_to_C", etc.
    pred_map = {
        "N_to_C": predictions.get("N", 0.0),
        "S_to_C": predictions.get("S", 0.0),
        "E_to_C": predictions.get("E", 0.0),
        "W_to_C": predictions.get("W", 0.0),
    }
    nP = normalize({k: pred_map.get(k, 0.0) for k in lanes})

    score = {}
    for k in lanes:
        s = wQ*nQ[k] + wW*nW[k] + wT*nT[k] + wA*nA[k] + wP*nP[k]
        # Optional bias for 'major' axis if you want to favour NS or EW
        if major_axis:
            if major_axis == "NS" and k in ("N_to_C", "S_to_C"):
                s += major_bias
            if major_axis == "EW" and k in ("E_to_C", "W_to_C"):
                s += major_bias
        score[k] = s
    return score

# === Main controller ===
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumo", default="sumo-gui")
    parser.add_argument("--config", default="sumo/cfg.sumocfg")

    # Timing
    parser.add_argument("--min_green", type=int, default=12, help="minimum green hold (s)")
    parser.add_argument("--max_green", type=int, default=45, help="maximum green cap (s)")
    parser.add_argument("--amber", type=int, default=3, help="yellow time (s)")
    parser.add_argument("--all_red", type=int, default=1, help="all-red clearance (s)")

    # Hold & gap tuning
    parser.add_argument("--target_clear_frac", type=float, default=0.6,
                        help="fraction of starting queue to clear before release (0-1)")
    parser.add_argument("--min_served", type=int, default=5,
                        help="minimum vehicles to serve before considering release")
    parser.add_argument("--gap_out", type=float, default=3.0,
                        help="if no queued vehicles near stop line for this many seconds (after min_green) -> gap-out")

    # Fairness / starvation protection
    parser.add_argument("--red_max", type=int, default=90,
                        help="if lane has waited more than this (s), it must be served next")
    parser.add_argument("--weights", type=str, default="0.5,0.35,0.1,0.05",
                        help="weights for [queue, avg_wait, time_since_green, arrivals_rate]")
    parser.add_argument("--w_pred", type=float, default=0.5, help="Weight for ML predicted density")

    # Optional corridor bias (like standard major/minor intersection)
    parser.add_argument("--major_axis", type=str, default="", choices=["", "NS", "EW"])
    parser.add_argument("--major_bias", type=float, default=0.05,
                        help="small score bonus for major axis lanes")
    
    # ML Data Collection
    parser.add_argument("--collect_data", action="store_true", help="Log training data for LSTM")

    args = parser.parse_args()

    wQ, wW, wT, wA = [float(x) for x in args.weights.split(",")]
    wP = args.w_pred

    ensure_dirs()
    traci = setup_traci(args.sumo, args.config)
    print("[controller] ✅ Connected to SUMO")

    dens = DensityEstimator()    # should count vehicles per inbound edge near stop line
    pred = Predictor()
    opt  = Optimizer(cycle=0, min_g=args.min_green,
                     max_g=args.max_green, amber=args.amber, all_red=args.all_red)

    tls_ids = traci.trafficlight.getIDList()
    if not tls_ids:
        sys.exit("❌ No traffic lights found.")
    tls_id = tls_ids[0]

    lane_map, nlinks = classify_links(traci, tls_id)
    LANES = list(lane_map.keys())
    print(f"[controller] Managing {tls_id} lanes: {LANES}")

    # Stats
    last_green_time  = {lane: -999.0 for lane in LANES}
    avg_wait_time    = {lane: 0.0 for lane in LANES}
    arrivals_rate    = {lane: 0.0 for lane in LANES}  # EMA of arrivals (veh/s)
    prev_queue       = {lane: 0   for lane in LANES}
    prev_time        = 0.0

    # Current green tracking
    active_lane      = LANES[0]
    phase            = "ALL_RED"
    next_switch      = 0.0

    # Green-hold bookkeeping
    green_start_time = 0.0
    start_queue      = 0
    gapsince         = 0.0   # time since last detected queue on active lane

    # Logging
    kpi_file = open("logs/kpis.csv", "w", newline="")
    writer = csv.DictWriter(kpi_file, fieldnames=[
        "sim_time","phase","active_lane","qN","qS","qE","qW",
        "avg_wait_N","avg_wait_S","avg_wait_E","avg_wait_W",
        "arrivals_N","arrivals_S","arrivals_E","arrivals_W",
        "avg_speed","veh_count"
    ])
    header_written = [False]

    # Training Data Logger
    train_file = None
    train_writer = None
    if args.collect_data:
        train_file = open("logs/training_data.csv", "w", newline="")
        train_writer = csv.DictWriter(train_file, fieldnames=[
            "sim_time",
            "density_N", "density_S", "density_E", "density_W",
            "queue_N", "queue_S", "queue_E", "queue_W",
            "speed_N", "speed_S", "speed_E", "speed_W"
        ])
        train_writer.writeheader()

    # Performance Logging
    perf_file = open("logs/performance.csv", "w", newline="")
    perf_writer = csv.DictWriter(perf_file, fieldnames=[
        "sim_time", "encrypt_ms", "predict_ms", "decision_ms", "total_step_ms"
    ])
    perf_writer.writeheader()

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            step_start = time.perf_counter()
            
            traci.simulationStep()
            t = traci.simulation.getTime()
            dt = max(1e-3, t - prev_time)

            # Beacons
            veh_ids = traci.vehicle.getIDList()
            # --- Collect beacons ---
            beacons = []
            waits = {lane: [] for lane in LANES}
            q_raw = {lane: 0 for lane in LANES}

            for vid in veh_ids:
                edge = traci.vehicle.getRoadID(vid)
                speed = traci.vehicle.getSpeed(vid)
                wt = traci.vehicle.getWaitingTime(vid)
                lane_pos = traci.vehicle.getLanePosition(vid)
                
                # --- NEW: Enhanced Beacon Data ---
                type_id = traci.vehicle.getTypeID(vid)
                lane_id = traci.vehicle.getLaneID(vid)
                lane_len = traci.lane.getLength(lane_id)
                is_ev = (type_id == "ev")

                beacons.append({
                    "veh_id": vid,
                    "edge_id": edge,
                    "speed_mps": speed,
                    "lane_pos": lane_pos,
                    "type_id": type_id,
                    "lane_len": lane_len,
                    "is_emergency": is_ev
                })
                if edge in LANES:
                    q_raw[edge] += 1
                    waits[edge].append(wt)

            # --- Profiling: Encryption/Decryption ---
            t0 = time.perf_counter()
            # --- NEW: Encrypt beacons for secure V2I ---
            secure_beacons = [encrypt_beacon(b) for b in beacons]

            # --- NEW: Decrypt beacons before using ---
            decrypted_beacons = [decrypt_beacon(b) for b in secure_beacons]
            t_encrypt = (time.perf_counter() - t0) * 1000.0

            # Density estimator (prefer stop-line counting)
            dens_map, qmap = dens.update(decrypted_beacons)
            queues = {lane: qmap.get(lane, q_raw.get(lane, 0)) for lane in LANES}

            # Use decrypted_beacons for logging avg_speed etc.
            # Calculate avg speed per lane
            lane_speeds = {l: [] for l in LANES}
            for b in decrypted_beacons:
                if b["edge_id"] in LANES:
                    lane_speeds[b["edge_id"]].append(b["speed_mps"])
            
            avg_speeds = {}
            for l in LANES:
                vals = lane_speeds[l]
                avg_speeds[l] = sum(vals)/len(vals) if vals else 13.89 
                if not vals: avg_speeds[l] = 0.0

            # --- Profiling: Prediction ---
            t0 = time.perf_counter()
            # Predict future density
            # Construct feature dict for predictor
            pred_input = {
                "density_N": dens_map.get("N", 0.0), "density_S": dens_map.get("S", 0.0),
                "density_E": dens_map.get("E", 0.0), "density_W": dens_map.get("W", 0.0),
                "queue_N": queues.get("N_to_C", 0), "queue_S": queues.get("S_to_C", 0),
                "queue_E": queues.get("E_to_C", 0), "queue_W": queues.get("W_to_C", 0),
                "speed_N": avg_speeds.get("N_to_C", 0.0), "speed_S": avg_speeds.get("S_to_C", 0.0),
                "speed_E": avg_speeds.get("E_to_C", 0.0), "speed_W": avg_speeds.get("W_to_C", 0.0)
            }
            pred_dens = pred.predict(pred_input)
            t_predict = (time.perf_counter() - t0) * 1000.0


            # Update EMA avg wait times
            for lane in LANES:
                obs = (sum(waits[lane]) / max(1, len(waits[lane]))) if waits[lane] else 0.0
                avg_wait_time[lane] = 0.7*avg_wait_time[lane] + 0.3*obs

            # Update arrivals-rate EMA (approx via dQ/dt clipped to >=0)
            alpha = 0.5
            for lane in LANES:
                dq = queues[lane] - prev_queue[lane]
                rate_in = max(0.0, dq / dt)
                arrivals_rate[lane] = alpha*rate_in + (1-alpha)*arrivals_rate[lane]

            # --- Profiling: Decision Logic ---
            t0 = time.perf_counter()
            # ---------- Phase machine ----------
            if phase == "ALL_RED" and t >= next_switch:
                # Starvation protection: if any lane red for too long, force service
                forced = None
                for lane in LANES:
                    if (t - last_green_time[lane]) >= args.red_max:
                        forced = lane
                        break

                # Skip empty lanes (actuated) unless forced by red_max
                nonempty = [l for l in LANES if queues.get(l, 0) > 0]
                candidate_lanes = nonempty if nonempty else LANES

                # Decide next lane
                time_since_green = {k: t - last_green_time[k] for k in LANES}
                score = score_lanes(
                    queues, avg_wait_time, time_since_green, arrivals_rate, pred_dens,
                    candidate_lanes, (wQ, wW, wT, wA, wP),
                    major_axis=args.major_axis or None,
                    major_bias=args.major_bias
                )

                if forced is not None:
                    next_lane = forced
                else:
                    next_lane = max(score, key=score.get) if score else active_lane

                active_lane = next_lane
                last_green_time[active_lane] = t

                # init green hold state
                green_start_time = t
                start_queue = queues.get(active_lane, 0)
                gapsince = 0.0

                # GREEN ON
                traci.trafficlight.setRedYellowGreenState(
                    tls_id, make_state(nlinks, [active_lane], lane_map, char="G")
                )
                phase = "GREEN"
                print(f"[{t:6.1f}s] GREEN {active_lane} | start_q={start_queue} | "
                      f"score={round(score.get(active_lane, 0.0),3) if score else 'NA'}")

            elif phase == "GREEN":
                elapsed = t - green_start_time
                curr_q = queues.get(active_lane, 0)
                served = max(0, start_queue - curr_q)

                # Gap tracking: if queue present, reset; else accumulate
                if curr_q > 0:
                    gapsince = 0.0
                else:
                    gapsince += dt

                # Dynamic target clearance: longer if arrivals are high
                arr = arrivals_rate.get(active_lane, 0.0)
                dyn_clear_frac = min(0.9, args.target_clear_frac + 0.25 * (arr / (arr + 1e-6)))
                target_served = max(args.min_served, int(dyn_clear_frac * max(1, start_queue)))

                # Release conditions
                min_ok = elapsed >= args.min_green
                clear_ok = served >= target_served
                gap_ok = (elapsed >= args.min_green) and (gapsince >= args.gap_out)
                maxed = elapsed >= args.max_green

                # If no demand anywhere, still cycle politely after min green
                global_demand = sum(queues.values())

                if (min_ok and (clear_ok or gap_ok)) or maxed or (min_ok and global_demand == 0):
                    # YELLOW
                    traci.trafficlight.setRedYellowGreenState(
                        tls_id, make_state(nlinks, [active_lane], lane_map, char="y")
                    )
                    phase = "YELLOW"
                    next_switch = t + args.amber
                    print(f"[{t:6.1f}s] YELLOW {active_lane} | "
                          f"elapsed={elapsed:.1f}s served={served}/{start_queue} "
                          f"gap={gapsince:.1f}s arr={arr:.2f}")

                # else hold green

            elif phase == "YELLOW" and t >= next_switch:
                # ALL RED
                traci.trafficlight.setRedYellowGreenState(
                    tls_id, make_state(nlinks, [], lane_map, char="r")
                )
                phase = "ALL_RED"
                next_switch = t + args.all_red
                print(f"[{t:6.1f}s] ALL_RED | clearing")
            
            t_decision = (time.perf_counter() - t0) * 1000.0

            # ---------- Logging ----------
            avg_speed = (sum(b["speed_mps"] for b in beacons) / max(1, len(beacons))) if beacons else 0.0
            writer_row = {
                "sim_time": t, "phase": phase, "active_lane": active_lane,
                "qN": queues.get("N_to_C", 0), "qS": queues.get("S_to_C", 0),
                "qE": queues.get("E_to_C", 0), "qW": queues.get("W_to_C", 0),
                "avg_wait_N": round(avg_wait_time["N_to_C"], 2),
                "avg_wait_S": round(avg_wait_time["S_to_C"], 2),
                "avg_wait_E": round(avg_wait_time["E_to_C"], 2),
                "avg_wait_W": round(avg_wait_time["W_to_C"], 2),
                "arrivals_N": round(arrivals_rate["N_to_C"], 3),
                "arrivals_S": round(arrivals_rate["S_to_C"], 3),
                "arrivals_E": round(arrivals_rate["E_to_C"], 3),
                "arrivals_W": round(arrivals_rate["W_to_C"], 3),
                "avg_speed": round(avg_speed, 2),
                "veh_count": len(beacons)
            }
            # lazy init writer once
            if not header_written[0]:
                writer = csv.DictWriter(kpi_file, fieldnames=list(writer_row.keys()))
            write_row(writer, writer_row, header_written)

            # update prevs
            prev_time = t
            for lane in LANES:
                prev_queue[lane] = queues[lane]
            
            # Log training data
            if train_writer:
                # We already calculated avg_speeds above
                train_writer.writerow({
                    "sim_time": t,
                    "density_N": dens_map.get("N", 0.0),
                    "density_S": dens_map.get("S", 0.0),
                    "density_E": dens_map.get("E", 0.0),
                    "density_W": dens_map.get("W", 0.0),
                    "queue_N": queues.get("N_to_C", 0),
                    "queue_S": queues.get("S_to_C", 0),
                    "queue_E": queues.get("E_to_C", 0),
                    "queue_W": queues.get("W_to_C", 0),
                    "speed_N": avg_speeds.get("N_to_C", 0.0),
                    "speed_S": avg_speeds.get("S_to_C", 0.0),
                    "speed_E": avg_speeds.get("E_to_C", 0.0),
                    "speed_W": avg_speeds.get("W_to_C", 0.0)
                })
            
            # Log performance
            t_total = (time.perf_counter() - step_start) * 1000.0
            perf_writer.writerow({
                "sim_time": t,
                "encrypt_ms": round(t_encrypt, 3),
                "predict_ms": round(t_predict, 3),
                "decision_ms": round(t_decision, 3),
                "total_step_ms": round(t_total, 3)
            })
            perf_file.flush()

    finally:
        if train_file: train_file.close()
        kpi_file.close()
        perf_file.close()
        traci.close(False)

if __name__ == "__main__":
    main()
