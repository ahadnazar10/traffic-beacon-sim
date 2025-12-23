import math

class Optimizer:
    """
    Smoothed adaptive signal optimizer with hysteresis and queue weighting.
    """

    def __init__(self, cycle=60, min_g=8, max_g=50, amber=3, all_red=1):
        self.cycle = cycle
        self.min_g = min_g
        self.max_g = max_g
        self.amber = amber
        self.all_red = all_red

        # For smoothing
        self.prev_ns = 0
        self.prev_ew = 0
        self.prev_plan = {"NS": cycle/2, "EW": cycle/2}

    def compute(self, dens_map):
        """
        Compute adaptive plan with smoothing and hysteresis.
        dens_map keys: N, S, E, W (density 0–1)
        """
        # --- 1. Combine & weight queues ---
        ns_density = (dens_map.get("N", 0) + dens_map.get("S", 0)) / 2
        ew_density = (dens_map.get("E", 0) + dens_map.get("W", 0)) / 2

        # --- 2. Apply smoothing (EMA filter) ---
        alpha = 0.4
        ns_smooth = alpha * ns_density + (1 - alpha) * self.prev_ns
        ew_smooth = alpha * ew_density + (1 - alpha) * self.prev_ew

        self.prev_ns, self.prev_ew = ns_smooth, ew_smooth

        # --- 3. Compute density ratio ---
        total = ns_smooth + ew_smooth
        if total == 0:
            g_ns = g_ew = self.cycle / 2
        else:
            ratio_ns = ns_smooth / total
            ratio_ew = ew_smooth / total

            # Weighted toward busy approaches
            g_ns = self.cycle * ratio_ns
            g_ew = self.cycle * ratio_ew

        # --- 4. Clamp values ---
        g_ns = max(self.min_g, min(self.max_g, g_ns))
        g_ew = max(self.min_g, min(self.max_g, g_ew))

        # --- 5. Apply hysteresis (only switch significantly) ---
        diff = abs(g_ns - self.prev_plan["NS"])
        if diff < 4:  # don't flip if change small
            g_ns = self.prev_plan["NS"]
            g_ew = self.prev_plan["EW"]

        # --- 6. Smooth adjustment ---
        step_limit = 5
        g_ns = self._approach(self.prev_plan["NS"], g_ns, step_limit)
        g_ew = self._approach(self.prev_plan["EW"], g_ew, step_limit)

        # --- 7. Normalize total ---
        norm_factor = g_ns + g_ew
        if norm_factor > 0:
            scale = (self.cycle - 2 * (self.amber + self.all_red)) / norm_factor
            g_ns *= scale
            g_ew *= scale

        plan = {"NS": round(g_ns, 1), "EW": round(g_ew, 1)}
        self.prev_plan = plan
        return plan

    def _approach(self, prev, target, max_step):
        """Limit change per cycle (smoothing control)."""
        if target > prev + max_step:
            return prev + max_step
        elif target < prev - max_step:
            return prev - max_step
        return target

    def preempt_plan(self, corridor="WE"):
        """Emergency override."""
        if corridor == "WE":
            return {"NS": self.min_g, "EW": self.max_g}
        elif corridor == "NS":
            return {"NS": self.max_g, "EW": self.min_g}
        else:
            return {"NS": self.cycle/2, "EW": self.cycle/2}

    def apply_plan(self, traci, tls_id, plan, phase_ns, phase_ew):
        """Simplified application — just select which direction should go."""
        g_ns, g_ew = plan["NS"], plan["EW"]
        if g_ns >= g_ew:
            traci.trafficlight.setPhase(tls_id, phase_ns)
        else:
            traci.trafficlight.setPhase(tls_id, phase_ew)
