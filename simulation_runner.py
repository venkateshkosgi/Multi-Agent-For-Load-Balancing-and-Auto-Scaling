import threading
import time
from environment import Environment
from agents import LoadBalancerAgent, QLearningScalingAgent

latest_metrics = {}
simulation_running = True
env = Environment()
scaling_agent = None

def add_user_request(service_id):
    env.add_user_request(service_id)

def run_simulation():
    global latest_metrics, env, scaling_agent
    scaling_agent = QLearningScalingAgent(alpha=0.1, gamma=0.9, epsilon=0.1, cooldown=2)
    load_balancer = LoadBalancerAgent(scaling_agent=scaling_agent)

    step = 0
    while simulation_running:
        # Load balancer acts (adjusts weights and communicates)
        load_balancer.act(env)

        # Scaling agent decides and acts for each service
        scaling_actions = {}
        scaling_rewards = {}
        for service_id, service in env.services.items():
            metrics = env.get_global_metrics()[service_id]
            action, reward, _ = scaling_agent.decide(env, service_id, metrics)
            scaling_actions[service_id] = action
            scaling_rewards[service_id] = reward

        # Advance environment (processes accumulated user requests)
        env.step()

        # After step, update Q‑tables with next state
        for service_id in env.services:
            next_metrics = env.get_global_metrics()[service_id]
            scaling_agent.after_step_update(env, service_id, next_metrics)

        # Collect metrics for frontend
        metrics = env.get_global_metrics()
        metrics['time_step'] = env.time_step
        metrics['total_instances'] = sum(len(s.instances) for s in env.services.values())
        metrics['agent_actions'] = {
            'scaling': scaling_actions,
            'load_balancer': load_balancer.last_action
        }
        metrics['scaling_rewards'] = scaling_rewards

        latest_metrics = metrics

        # Console trace
        print(f"\n--- Step {env.time_step} ---")
        for sid, service in env.services.items():
            cpu = service.get_avg_cpu()
            instances = len(service.instances)
            action = scaling_actions.get(sid, "none")
            reward = scaling_rewards.get(sid, 0)
            print(f"{sid}: CPU={cpu:.1f}%, Inst={instances}, Action={action}, Reward={reward:.2f}")
        print(f"Load balancer: {load_balancer.last_action}")

        # Print Q‑table snapshot every 5 steps
        if step % 5 == 0:
            print("\n--- Q-table snapshot (first 10 entries) ---")
            qtable = scaling_agent.get_q_table()
            count = 0
            for key, value in qtable.items():
                if count < 10:
                    print(f"{key}: {value:.2f}")
                    count += 1
            if len(qtable) > 10:
                print(f"... and {len(qtable)-10} more entries")
            print("-------------------------------------------\n")

        step += 1
        time.sleep(1)   # 1 second per step

def start_simulation():
    thread = threading.Thread(target=run_simulation, daemon=True)
    thread.start()

def get_latest_metrics():
    return latest_metrics

def get_q_table():
    if scaling_agent:
        return scaling_agent.get_q_table()
    return {}

def stop_simulation():
    global simulation_running
    simulation_running = False