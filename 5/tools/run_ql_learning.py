#!/usr/bin/env python
"""
Headless run of the demo's `learning` mode (mdp.visualize_learning: 500
episodes x 200 steps, same agent construction as the demo).  Counts goal /
lava arrivals and total reward, saves the final frame of the visualizer to
5/screenshots/<name>.png.  Same flags as the demo plus --name and --seed.
"""
import os, sys, argparse, random
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy
HERE = os.path.dirname(os.path.abspath(__file__))
A5 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(A5, "simple_rl", "examples"))
from q_learning_viz_example import generate_MDP, parse_args
from simple_rl.agents import QLearningAgent
from simple_rl.utils import mdp_visualizer as mdpv
from simple_rl.tasks.grid_world.grid_visualizer import _draw_state
import pygame

extra = argparse.ArgumentParser(add_help=False)
extra.add_argument("--name", required=True)
extra.add_argument("--seed", type=int, default=0)
ours, rest = extra.parse_known_args()
sys.argv = [sys.argv[0]] + rest
args = parse_args()
random.seed(ours.seed); numpy.random.seed(ours.seed)

mdp = generate_MDP(args.width, args.height, args.i_loc, args.g_loc,
                   args.l_loc, args.gamma, args.Walls, args.slip)
agent = QLearningAgent(mdp.get_actions(), epsilon=args.epsilon, alpha=args.alpha,
                       gamma=args.gamma, explore=args.explore, anneal=args.anneal)

stats = {"goal": 0, "lava": 0, "reward": 0.0, "steps": 0, "per100": []}
orig = mdp.execute_agent_action
def counted(action):
    r, ns = orig(action)
    stats["reward"] += r; stats["steps"] += 1
    if (int(ns.x), int(ns.y)) in mdp.goal_locs: stats["goal"] += 1
    elif (int(ns.x), int(ns.y)) in mdp.lava_locs: stats["lava"] += 1
    return r, ns
mdp.execute_agent_action = counted
# Snapshot goal count every 100 episodes via end_of_episode.
ep = {"n": 0}
orig_eoe = agent.end_of_episode
def eoe():
    ep["n"] += 1
    if ep["n"] % 100 == 0:
        stats["per100"].append((ep["n"], stats["goal"], round(stats["reward"], 1)))
    orig_eoe()
agent.end_of_episode = eoe

mdpv.visualize_learning(mdp, agent, _draw_state, delay=0, num_ep=500, num_steps=200)
out = os.path.join(A5, "screenshots", ours.name + ".png")
pygame.image.save(pygame.display.get_surface(), out)
print("anneal={} epsilon(final)={:.4f} alpha(final)={:.4f}".format(agent.anneal, agent.epsilon, agent.alpha))
print("episodes={} steps={} goals={} lava={} total_reward={:.1f}".format(ep["n"], stats["steps"], stats["goal"], stats["lava"], stats["reward"]))
print("cumulative (episode, goals so far, reward so far):", stats["per100"])
print("Saved " + out)
