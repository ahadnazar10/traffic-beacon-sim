class EmergencyManager:
    def __init__(self, corridor=("W_to_C","C_to_E")):
        self.corridor = corridor

    def check(self, beacons):
        # If any EV on the inbound edge of W_to_C, trigger
        for b in beacons:
            if b["is_emergency"] and b["edge_id"] == self.corridor[0]:
                return {"active": True, "edge": b["edge_id"]}
        return {"active": False}
