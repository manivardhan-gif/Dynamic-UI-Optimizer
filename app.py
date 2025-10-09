import numpy as np
import json
import os
import math
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

# --- Part 1: The Reinforcement Learning Agent (UCB1) ---
class UCB1Agent:
    """An agent that uses the Upper Confidence Bound algorithm to make decisions."""

    def __init__(self, actions):
        self.actions = actions
        self.num_actions = len(actions)
        self.reset()

    def reset(self):
        """Resets the agent's learned knowledge to its initial state."""
        self.q_values = np.zeros(self.num_actions)
        self.action_counts = np.zeros(self.num_actions)
        self.total_counts = 0
        print("Agent memory has been reset.")

    def choose_action(self):
        """Chooses the best action using the UCB1 formula."""
        self.total_counts += 1

        # First, ensure every action is tried at least once
        unexplored_actions = np.where(self.action_counts == 0)[0]
        if len(unexplored_actions) > 0:
            action_index = unexplored_actions[0]
            return self.actions[action_index], int(action_index)

        # UCB1 formula: Q(a) + sqrt(2 * log(N) / n(a))
        # This balances exploiting the best-known action with exploring others.
        exploration_bonus = np.sqrt(2 * math.log(self.total_counts) / self.action_counts)
        ucb_values = self.q_values + exploration_bonus
        
        action_index = np.argmax(ucb_values)
        return self.actions[action_index], int(action_index)

    def update(self, action_index, reward):
        """Updates the agent's knowledge based on the reward received."""
        self.action_counts[action_index] += 1
        # Incremental average update
        step_size = 1.0 / self.action_counts[action_index]
        self.q_values[action_index] += step_size * (reward - self.q_values[action_index])
        print(f"Updated Action {action_index}: New Q-Value = {self.q_values[action_index]:.3f}")

    def save_state(self, filepath="agent_state.json"):
        """Saves the agent's memory to a file."""
        state = {
            "q_values": self.q_values.tolist(),
            "action_counts": self.action_counts.tolist(),
            "total_counts": self.total_counts
        }
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=4)

    def load_state(self, filepath="agent_state.json"):
        """Loads the agent's memory from a file."""
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                state = json.load(f)
                self.q_values = np.array(state.get("q_values", [0.0]*self.num_actions))
                self.action_counts = np.array(state.get("action_counts", [0.0]*self.num_actions))
                self.total_counts = state.get("total_counts", 0)
            print(f"Agent state loaded from {filepath}")
        else:
            print("No agent_state.json found. Starting with a fresh agent.")

# --- Part 2: Flask Web Server Setup ---
app = Flask(__name__)
CORS(app) # Allows the frontend to communicate with this backend

# Define the actions based on your new HTML file's JavaScript
ACTIONS = [
    {"text": "View My Research", "color": "bg-sky-500", "hover": "hover:bg-sky-600", "shadow": "shadow-sky-500/50"},
    {"text": "Explore Projects", "color": "bg-emerald-500", "hover": "hover:bg-emerald-600", "shadow": "shadow-emerald-500/50"},
    {"text": "Contact Me", "color": "bg-amber-500", "hover": "hover:bg-amber-600", "shadow": "shadow-amber-500/50"}
]

agent = UCB1Agent(actions=ACTIONS)
agent.load_state()

# --- Part 3: API Endpoints (The routes the frontend will call) ---
@app.route('/')
def home():
    """Serves the main HTML page."""
    return render_template('index.html')

@app.route('/get-ui-config', methods=['GET'])
def get_ui_config():
    """The frontend calls this to ask the agent which button to show."""
    action, action_index = agent.choose_action()
    return jsonify({"action": action, "action_index": action_index})

@app.route('/log-reward', methods=['POST'])
def log_reward():
    """The frontend calls this to tell the agent the result of its choice."""
    data = request.json
    agent.update(data['action_index'], data['reward'])
    agent.save_state()
    return jsonify({"status": "success"})

@app.route('/get-agent-stats', methods=['GET'])
def get_agent_stats():
    """The frontend calls this to get data to display in the chart."""
    return jsonify({
        "q_values": agent.q_values.tolist(),
        "action_counts": agent.action_counts.tolist()
    })

@app.route('/reset-agent', methods=['POST'])
def reset_agent():
    """The frontend calls this when the user clicks the reset button."""
    agent.reset()
    agent.save_state()
    return jsonify({"status": "success"})

# --- Part 4: Run the Server ---
if __name__ == '__main__':
    # Using 'adhoc' SSL context allows the server to run over HTTPS,
    # which is required for modern web applications.
    print("Starting server on https://127.0.0.1:5000")
    print("Open your web browser and navigate to the link above.")
    print("You will need to accept the self-signed certificate warning the first time.")
    app.run(debug=True, ssl_context='adhoc', port=5000)