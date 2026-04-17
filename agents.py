import numpy as np
import random

class BaseAgent:
    def __init__(self, name):
        self.name = name
        self.last_action = None

class LoadBalancerAgent(BaseAgent):
    def __init__(self, scaling_agent=None):
        super().__init__("LoadBalancerAgent")
        self.scaling_agent = scaling_agent

    def utility_based_weights(self, service):
        instances = service.instances
        if not instances:
            return []
        # Only consider active instances for weights
        scores = [1.0 / (inst.cpu + 1.0) if inst.active else 0 for inst in instances]
        total = sum(scores)
        if total == 0:
            # If all failed, give equal weight to all (they will be ignored anyway)
            return [1.0/len(instances)] * len(instances)
        return [s/total for s in scores]

    def act(self, env):
        for service in env.services.values():
            new_weights = self.utility_based_weights(service)
            service.routing_weights = new_weights
        self.last_action = "adjusted weights by CPU"

        if self.scaling_agent:
            for service_id, service in env.services.items():
                cpu = service.get_avg_cpu()
                active_instances = sum(1 for i in service.instances if i.active)
                load_per_inst = cpu / active_instances if active_instances > 0 else 0
                self.scaling_agent.receive_load_info(service_id, load_per_inst)

class QLearningScalingAgent(BaseAgent):
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.1, cooldown=2):
        super().__init__("QLearningScalingAgent")
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.cooldown = cooldown
        self.cooldown_remaining = 0

        self.cpu_bins = [0, 30, 70, 101]
        self.instance_bins = [1, 2, 3, 4, 5, 6]
        self.load_bins = [0, 10, 20, 30, 101]

        self.q_table = {}
        self.prev_state = {}
        self.prev_action = {}
        self.prev_reward = {}
        self.load_info = {}

        self.actions = ["scale_up", "scale_down", "no_action"]

    def discretize(self, cpu, instances, load_per_inst):
        cpu_idx = np.digitize(cpu, self.cpu_bins) - 1
        inst_idx = np.digitize(instances, self.instance_bins) - 1
        load_idx = np.digitize(load_per_inst, self.load_bins) - 1
        return (cpu_idx, inst_idx, load_idx)

    def get_q(self, service_id, state, action):
        return self.q_table.get((service_id, state, action), 0.0)

    def set_q(self, service_id, state, action, value):
        self.q_table[(service_id, state, action)] = value

    def receive_load_info(self, service_id, load_per_inst):
        self.load_info[service_id] = load_per_inst

    def choose_action(self, service_id, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_vals = [self.get_q(service_id, state, a) for a in self.actions]
            max_q = max(q_vals)
            best_actions = [a for a, q in zip(self.actions, q_vals) if q == max_q]
            return random.choice(best_actions)

    def compute_reward(self, cpu, instances, action, predicted=None):
        reward = -cpu - 0.2 * instances
        if action == "scale_up" and cpu < 50:
            reward -= 10
        elif action == "scale_down" and instances <= 1:
            reward -= 10
        # Bonus for predictive scaling: if predicted load high and we scaled up, add small bonus
        if predicted and predicted > instances * 5 * 0.8 and action == "scale_up":
            reward += 5
        return reward

    def update_q(self, service_id, state, action, reward, next_state):
        old_q = self.get_q(service_id, state, action)
        next_max = max([self.get_q(service_id, next_state, a) for a in self.actions])
        new_q = old_q + self.alpha * (reward + self.gamma * next_max - old_q)
        self.set_q(service_id, state, action, new_q)

    def decide(self, env, service_id, metrics):
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return "no_action", 0.0, "Cooldown"

        cpu = metrics["avg_cpu"]
        instances = metrics["active_instances"]  # use active instances
        load_per_inst = self.load_info.get(service_id, cpu / instances if instances > 0 else 0)
        predicted = metrics.get("predicted_requests", 0)

        state = self.discretize(cpu, instances, load_per_inst)

        # Predictive scaling: if predicted > 80% of current capacity, force scale_up
        capacity = instances * 5
        if predicted > 0.8 * capacity and instances < 5:
            action = "scale_up"
        else:
            action = self.choose_action(service_id, state)

        if action == "scale_up":
            env.services[service_id].add_instance()
            self.cooldown_remaining = self.cooldown
        elif action == "scale_down":
            env.services[service_id].remove_instance()
            self.cooldown_remaining = self.cooldown

        reward = self.compute_reward(cpu, instances, action, predicted)
        self.prev_state[service_id] = state
        self.prev_action[service_id] = action
        self.prev_reward[service_id] = reward

        return action, reward, f"RL: {action} (reward={reward:.2f})"

    def after_step_update(self, env, service_id, next_metrics):
        if service_id not in self.prev_state:
            return
        state = self.prev_state[service_id]
        action = self.prev_action[service_id]
        reward = self.prev_reward[service_id]

        cpu = next_metrics["avg_cpu"]
        instances = next_metrics["active_instances"]
        load_per_inst = self.load_info.get(service_id, cpu / instances if instances > 0 else 0)
        next_state = self.discretize(cpu, instances, load_per_inst)

        self.update_q(service_id, state, action, reward, next_state)

        del self.prev_state[service_id]
        del self.prev_action[service_id]
        del self.prev_reward[service_id]

    def get_q_table(self):
        return {str(k): v for k, v in self.q_table.items()}