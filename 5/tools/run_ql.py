#!/usr/bin/env python
"""
Headless driver for simple_rl/examples/q_learning_viz_example.py in `agent`
mode.  Builds the MDP and the Q-learning agent exactly as the demo does
(same generate_MDP, same QLearningAgent arguments, same run_agents_on_mdp
settings: 5 instances x 60 episodes x 200 steps, with a Random agent for
comparison), but does not pop the plot open.  The cumulative-reward plot the
demo would show is converted from PDF to 5/screenshots/<name>.png, and the
final average cumulative reward of each agent is printed.
Same flags as the demo, plus --name and --seed.
"""
import os, sys, argparse, ast, shutil, random, tempfile
import numpy

HERE = os.path.dirname(os.path.abspath(__file__))
A5 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(A5, "simple_rl", "examples"))
import matplotlib
matplotlib.use("Agg")

from q_learning_viz_example import generate_MDP, parse_args
from simple_rl.agents import QLearningAgent, RandomAgent
from simple_rl.run_experiments import run_agents_on_mdp

# Reuse the demo's own argparser so defaults are identical, then add ours.
extra = argparse.ArgumentParser(add_help=False)
extra.add_argument("--name", required=True)
extra.add_argument("--seed", type=int, default=0)
ours, rest = extra.parse_known_args()
sys.argv = [sys.argv[0]] + rest
args = parse_args()

random.seed(ours.seed)
numpy.random.seed(ours.seed)

mdp = generate_MDP(args.width, args.height, args.i_loc, args.g_loc,
                   args.l_loc, args.gamma, args.Walls, args.slip)
ql_agent = QLearningAgent(mdp.get_actions(), epsilon=args.epsilon,
                          alpha=args.alpha, gamma=args.gamma,
                          explore=args.explore, anneal=args.anneal)
rand_agent = RandomAgent(actions=mdp.get_actions())

print("Settings: epsilon={} alpha={} gamma={} explore={} anneal={} walls={}".format(
    args.epsilon, args.alpha, args.gamma, args.explore, args.anneal, len(args.Walls)))

# Count goal / lava arrivals per agent (the demo does not report these).
current = {"agent": None}
counts = {"Random": [0, 0], "Q": [0, 0]}
for ag, key in ((rand_agent, "Random"), (ql_agent, "Q")):
    orig_act = ag.act
    def tagged(state, reward, _o=orig_act, _k=key, **kw):
        current["agent"] = _k
        return _o(state, reward, **kw)
    ag.act = tagged
orig_exec = mdp.execute_agent_action
def counted_exec(action):
    r, ns = orig_exec(action)
    if (int(ns.x), int(ns.y)) in mdp.goal_locs: counts[current["agent"]][0] += 1
    elif (int(ns.x), int(ns.y)) in mdp.lava_locs: counts[current["agent"]][1] += 1
    return r, ns
mdp.execute_agent_action = counted_exec

tmp = tempfile.mkdtemp(prefix="ql_")
run_agents_on_mdp([rand_agent, ql_agent], mdp, open_plot=False,
                  episodes=60, steps=200, instances=5, success_reward=1,
                  dir_for_plot=tmp)

total_eps = 5 * 60
for k, (g, l) in counts.items():
    print("{}: reached goal in {}/{} episodes, hit lava in {}/{}".format(k, g, total_eps, l, total_eps))
# Per-episode reward averaged over the 5 instances (first 10 vs last 10 episodes).
import numpy as np
for ag in (rand_agent, ql_agent):
    rows = [[float(x) for x in line.strip().strip(",").split(",")]
            for line in open(os.path.join(tmp, str(mdp), str(ag) + ".csv")) if line.strip()]
    m = np.mean(rows, axis=0)
    print("{}: avg reward/episode, episodes 1-10 = {:.2f}, episodes 51-60 = {:.2f}".format(
        str(ag), m[:10].mean(), m[-10:].mean()))

# The library saves <tmp>/<mdp>/cumulative_reward.pdf; rasterise it.
pdf = os.path.join(tmp, str(mdp), "cumulative_reward.pdf")
import pymupdf
doc = pymupdf.open(pdf)
out = os.path.join(A5, "screenshots", ours.name + ".png")
doc[0].get_pixmap(dpi=130).save(out)
shutil.rmtree(tmp, ignore_errors=True)
print("Saved " + out)
