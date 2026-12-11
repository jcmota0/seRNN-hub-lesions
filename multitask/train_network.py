"""Train one of Yang et al.'s (2019) 20-task networks, with or without a wiring cost.

Uses Yang et al.'s code (~/research/multitask, branch mac-tf2) with their reference
settings, the same as their pretrained networks: softplus units, diagonal starting
weights, 256 units, all 20 tasks, Context DM tasks shown 5 times as often.

The only addition is a wiring cost on the recurrent weights (network.py):
  --cost se   the authors' seRNN cost (SE1_sWc from replication/authors_code.py),
              with the 256 units on an 8 x 8 x 4 grid
  --cost l1   L1 on the recurrent weights, as in Achterberg et al.'s control networks
  --cost none no wiring cost, as in Yang et al.
The seRNN cost applies to the connections between units only, not to self-connections
(see the comment in network.py for why).
Training stops with an error, keeping the last good network, if the cost becomes NaN.

Usage:
  python multitask/train_network.py --cost se --strength 1e-5 --seed 0 --trials 200000
The network and Yang et al.'s training log are saved in the output folder.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser('~/research/multitask'))   # Yang et al.'s code
sys.path.insert(0, os.path.join(HERE, '..', 'replication'))       # authors_code.py (seRNN cost)
import train  # noqa: E402  (Yang et al.'s train.py)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cost', choices=['none', 'l1', 'se'], required=True)
    p.add_argument('--strength', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--trials', type=float, default=1e7, help="training trials (Yang et al.'s default: 1e7)")
    p.add_argument('--out', default=None, help='output folder (default: ~/seRNN-multitask/<cost>_<strength>_<seed>)')
    args = p.parse_args()

    out = os.path.expanduser(args.out or f'~/seRNN-multitask/{args.cost}_{args.strength:g}_{args.seed}')
    hp = {'activation': 'softplus', 'w_rec_init': 'diag'}   # Yang et al.'s reference networks
    if args.cost == 'se':
        hp.update({'se_weight': args.strength, 'se_grid': [8, 8, 4]})
    elif args.cost == 'l1':
        hp.update({'l1_rec': args.strength})

    t0 = time.time()
    train.train(out, hp=hp, ruleset='all', rule_prob_map={'contextdm1': 5, 'contextdm2': 5},
                seed=args.seed, max_steps=args.trials)
    seconds = time.time() - t0
    json.dump({'cost': args.cost, 'strength': args.strength, 'seed': args.seed,
               'trials': args.trials, 'train_seconds': seconds},
              open(os.path.join(out, 'run.json'), 'w'), indent=1)
    print(f'TOTAL TRAIN SECONDS {seconds:.1f}')


if __name__ == '__main__':
    main()
