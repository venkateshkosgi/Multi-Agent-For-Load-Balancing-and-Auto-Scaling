import numpy as np
from collections import deque

class Instance:
    def __init__(self, instance_id, service_id):
        self.instance_id = instance_id
        self.service_id = service_id
        self.cpu = 0.0
        self.latency = 0.0
        self.active = True   # for failure simulation

    def update_metrics(self, requests_per_instance):
        if not self.active:
            self.cpu = 0
            self.latency = 0
            return
        self.cpu = min(100, requests_per_instance * 10)
        self.latency = 50 + self.cpu * 2

    def fail(self):
        self.active = False
        self.cpu = 0
        self.latency = 0

    def recover(self):
        self.active = True

class Service:
    def __init__(self, service_id, initial_instances=1, max_requests_per_instance=5):
        self.id = service_id
        self.instances = [Instance(i, service_id) for i in range(initial_instances)]
        self.routing_weights = [1.0/initial_instances] * initial_instances
        self.max_per_instance = max_requests_per_instance
        self.last_requests = 0
        # For predictive scaling: store request history (last 5 steps)
        self.request_history = deque(maxlen=5)

    def add_instance(self):
        new_id = len(self.instances)
        self.instances.append(Instance(new_id, self.id))
        self.routing_weights = [1.0/len(self.instances)] * len(self.instances)

    def remove_instance(self):
        if len(self.instances) > 1:
            self.instances.pop()
            self.routing_weights = [1.0/len(self.instances)] * len(self.instances)

    def fail_random_instance(self):
        active_instances = [i for i in self.instances if i.active]
        if active_instances:
            import random
            inst = random.choice(active_instances)
            inst.fail()
            # Remove from routing weights? We'll set weight to 0 for failed instance
            for idx, i in enumerate(self.instances):
                if i == inst:
                    self.routing_weights[idx] = 0
            # Re-normalize weights
            total = sum(self.routing_weights)
            if total > 0:
                self.routing_weights = [w/total for w in self.routing_weights]
            return True
        return False

    def get_avg_cpu(self):
        active_cpus = [i.cpu for i in self.instances if i.active]
        return np.mean(active_cpus) if active_cpus else 0

    def get_avg_latency(self):
        active_lat = [i.latency for i in self.instances if i.active]
        return np.mean(active_lat) if active_lat else 0

    @property
    def total_capacity(self):
        active_count = sum(1 for i in self.instances if i.active)
        return active_count * self.max_per_instance

    def predict_next_requests(self):
        """Simple moving average prediction."""
        if len(self.request_history) == 0:
            return 0
        return int(np.mean(self.request_history))

class Environment:
    def __init__(self):
        self.services = {
            "order": Service("order", 1, 5),
            "payment": Service("payment", 1, 5),
            "search": Service("search", 1, 5)
        }
        self.time_step = 0
        self.user_requests = {"order": 0, "payment": 0, "search": 0}

    def add_user_request(self, service_id):
        self.user_requests[service_id] += 1

    def step(self):
        for service_id, service in self.services.items():
            total_requests = self.user_requests.get(service_id, 0)
            self.user_requests[service_id] = 0
            service.last_requests = total_requests
            service.request_history.append(total_requests)

            if total_requests > 0 and service.instances:
                # Distribute only to active instances
                active_indices = [idx for idx, inst in enumerate(service.instances) if inst.active]
                if not active_indices:
                    # All instances failed – no capacity
                    for inst in service.instances:
                        inst.update_metrics(0)
                    continue
                active_weights = [service.routing_weights[i] for i in active_indices]
                # Normalize active weights
                total_weight = sum(active_weights)
                if total_weight == 0:
                    active_weights = [1/len(active_indices)] * len(active_indices)
                else:
                    active_weights = [w/total_weight for w in active_weights]
                chosen_indices = np.random.choice(
                    active_indices,
                    size=total_requests,
                    p=active_weights
                )
                counts = np.bincount(chosen_indices, minlength=len(service.instances))
                for idx, inst in enumerate(service.instances):
                    inst.update_metrics(counts[idx])
            else:
                for inst in service.instances:
                    inst.update_metrics(0)

        self.time_step += 1

    def get_global_metrics(self):
        metrics = {}
        for sid, service in self.services.items():
            metrics[sid] = {
                "avg_cpu": service.get_avg_cpu(),
                "avg_latency": service.get_avg_latency(),
                "instances": len(service.instances),
                "active_instances": sum(1 for i in service.instances if i.active),
                "requests": service.last_requests,
                "capacity": service.total_capacity,
                "max_per_instance": service.max_per_instance,
                "predicted_requests": service.predict_next_requests()
            }
        metrics['time_step'] = self.time_step
        return metrics

    def fail_random_instance(self, service_id):
        if service_id in self.services:
            return self.services[service_id].fail_random_instance()
        return False