import json
from datetime import datetime

class TraceLogger:
    def __init__(self, filename=None):
        if filename is None:
            filename = f"trace_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        self.filename = filename
        self.entries = []

    def log(self, step, agent_name, observation, internal_state, utilities, action, result):
        entry = {
            "step": step,
            "agent": agent_name,
            "observation": observation,
            "internal_state": internal_state,
            "utilities": utilities,
            "action": action,
            "result": result
        }
        self.entries.append(entry)
        # Also print to console for immediate feedback (optional)
        print(f"Step {step} | {agent_name} | Action: {action}")

    def save(self):
        with open(self.filename, 'w') as f:
            json.dump(self.entries, f, indent=2)
        print(f"Trace saved to {self.filename}")