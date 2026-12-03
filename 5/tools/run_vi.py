#!/usr/bin/env python
"""
Headless driver for simple_rl/examples/value_iteration_update_viz_example.py.

Builds the MDP with the demo's own generate_MDP(), runs ValueIteration the
same way the demo does (run_vi_histories), prints the demo's timing line plus
the iteration count, renders the final frame and saves it to
5/screenshots/<name>.png.  Same flags as the demo, plus --name.
"""
import os, sys, time, threading, argparse, ast, shutil, glob

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
HERE = os.path.dirname(os.path.abspath(__file__))
A5 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(A5, "simple_rl", "examples"))
TMP = os.path.join(A5, "screenshots", "_tmp")
os.environ["SIMPLE_RL_SCREENSHOT_DIR"] = TMP

import pygame
from pygame.locals import KEYDOWN, K_s, K_ESCAPE
from value_iteration_update_viz_example import generate_MDP
from simple_rl.planning.ValueIterationClass import ValueIteration

p = argparse.ArgumentParser()
p.add_argument("-w", "--width", type=int, default=4)
p.add_argument("-H", "--height", type=int, default=3)
p.add_argument("-s", "--slip", type=float, default=0.05)
p.add_argument("-g", "--gamma", type=float, default=0.95)
p.add_argument("-il", "--i_loc", type=ast.literal_eval, default=(1, 1))
p.add_argument("-gl", "--g_loc", type=ast.literal_eval, default=[(3, 3)])
p.add_argument("-ll", "--l_loc", type=ast.literal_eval, default=[(3, 2)])
p.add_argument("-W", "--Walls", type=ast.literal_eval, default=[(2, 2)])
p.add_argument("-d", "--delta", type=float, default=0.0001)
p.add_argument("-m", "--max-iter", type=int, default=500)
p.add_argument("--name", required=True, help="output file name (no extension)")
args = p.parse_args()

mdp = generate_MDP(args.width, args.height, args.i_loc, args.g_loc,
                   args.l_loc, args.gamma, args.Walls, args.slip)

st = time.time()
vi = ValueIteration(mdp, max_iterations=args.max_iter, delta=args.delta)
num_hist, _, q_act_histories, val_histories = vi.run_vi_histories()
end = time.time()
print("Took {:.4f} seconds".format(end - st))
print("Iterations (history length): {}".format(num_hist))
print("Number of states: {}".format(len(vi.get_states())))
print("Value at init state {}: {}".format(mdp.get_init_state(), val_histories[-1][mdp.get_init_state()]))

def keys():
    time.sleep(0.8)
    pygame.event.post(pygame.event.Event(KEYDOWN, key=K_s, mod=0, unicode="s", scancode=0))
    time.sleep(0.5)
    pygame.event.post(pygame.event.Event(KEYDOWN, key=K_ESCAPE, mod=0, unicode="", scancode=0))
threading.Thread(target=keys, daemon=True).start()

mdp.visualize_policy_values(
    (lambda in_state: q_act_histories[-1][in_state]),
    (lambda curr_state: val_histories[-1][curr_state]))

saved = sorted(glob.glob(os.path.join(TMP, "*.png")))
dest = os.path.join(A5, "screenshots", args.name + ".png")
shutil.move(saved[-1], dest)
shutil.rmtree(TMP, ignore_errors=True)
print("Saved " + dest)
