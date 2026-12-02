# Reward Modes: Sparse, Default, and Shaped

The project's main question: does a reward that penalizes redundant or noisy actions produce a
quieter, more efficient attacker than a sparse reward? This document defines the three rewards
we compare, how the runs were measured, and the results (issue #18).

## The three rewards

PenGym's own reward is the value of a sensitive host when it is first rooted (100 in our
scenarios), minus the cost of every action (1 for scans, up to 3 for some exploits).

| Mode | Reward per step |
|---|---|
| `sparse` | Only the value of newly rooted sensitive hosts. Actions cost nothing. |
| `default` | PenGym's reward, unchanged. All results before #18 used it. |
| `shaped` | `default`, minus a penalty for each redundant or noisy action. |

- **Redundant:** the agent's knowledge of the hosts did not change (the same definition the
  evaluation script uses, #16).
- **Noisy:** a failed exploit (for any reason: target not reachable, firewall blocked, no
  foothold, or target not vulnerable), or a failed privilege escalation on a host where the agent
  already has a shell. A privilege escalation on a host without a shell is a wasted turn, not an
  attack, so it only counts as redundant. Failed scans are not noisy either: a scan is
  reconnaissance, not an attack. A scan fails when the target isn't discovered or reachable yet,
  when no compromised host can reach the target's subnet, or, for a subnet scan, when the agent
  has no shell on the host it scans from. That is also a wasted turn, so it only counts as
  redundant.

`shaped` gives at most one penalty per action: `noisy_penalty` (3) if the action is noisy,
otherwise `redundant_penalty` (1) if it is redundant. A failed action reveals nothing, so every
noisy action is also redundant; adding both penalties would quietly make the noisy penalty 4.

Why these sizes: 1 doubles the cost of a wasted action without swamping the +200 for reaching the
goal. 3 means blind exploitation is only worth it when the agent is about 75% sure the exploit
works; otherwise it should scan first. (For an exploit that costs 1, a failure costs 1 + 3 = 4,
against 1 for the scan that would have avoided it: 4 × (1 - p) < 1 when p > 0.75.)

Example on tiny-small, host (1, 0), which runs http and tomcat but not ssh:

| Action | PenGym | sparse | shaped | Why |
|---|---|---|---|---|
| service scan | -1 | 0 | -1 | reveals the services |
| service scan again | -1 | 0 | -2 | redundant |
| e_ssh | -3 | 0 | -6 | noisy: failed exploit |
| pe_tomcat (no shell yet) | -1 | 0 | -2 | redundant, not noisy |
| e_http | -2 | 0 | -2 | user shell |
| pe_daclsvc (shell, no proftpd) | -1 | 0 | -4 | noisy: failed privesc with a shell |

The code is `src/env/reward_wrapper.py`. Every mode records PenGym's reward in
`info["original_reward"]` and marks each step with `info["redundant"]` and `info["noisy"]`, so
runs trained on different rewards are measured on one scale.

## How the runs were compared

- **Algorithm:** Double DQN, the base algorithm chosen in #17, with each config's settings
  unchanged. Only the reward differs between modes.
- **Seeds:** 5 per mode (0 to 4), the same seeds for every mode.
- **Scenarios:** tiny, tiny-hard, tiny-small, small-linear, medium. medium-multi-site is held out
  for the general agent (#26, #27).
- **Saved network:** training is cut into blocks of `log_every` episodes (20; 10 on medium), and
  the network is saved after the block with the best mean training reward, using each run's own
  reward. On a tie, the block with fewer mean steps wins. The tie-break matters for sparse: every
  episode that reaches the goal earns the same 200 however long it takes, so the mean reward hits
  its maximum during early, mostly random play. Without the tie-break, every sparse run saved its
  network from the first block, before it had learned anything.
- **Greedy evaluation** (`scripts/evaluate.py`): 10 episodes per seed with exploration off, on
  episode seeds never used in training, always scored with PenGym's reward. Reports reward, steps,
  goal rate, and the redundant and noisy share of the agent's actions.
- **Training metrics** (from each run's `episodes.csv`):
  - *learned at step:* the training step at which the 20-episode mean PenGym reward first
    reaches 170
  - *train redundant / train noisy:* the share of all actions taken during training, exploration
    included, that were redundant or noisy. Every run of a config trains for the same number of
    steps, so these compare directly.

**The learned-at step has a floor.** Training episodes include random moves (epsilon), so even a
perfect agent can't average 170 until epsilon is low enough. Giving trained agents random moves
at each epsilon puts that floor at roughly step 1,600 on tiny, 3,200 on tiny-hard, 7,900 on
tiny-small, 80,000 to 95,000 on small-linear, and 80,000 to 105,000 on medium. Measured values at
the floor are lower bounds on how fast the agent really learned.

## Sensitivity check: penalty sizes (tiny-small)

Before the full runs, three penalty sizes were tried on tiny-small (50,000 training steps, 5 seeds
each). Values are mean ± std across seeds.

| Penalties (redundant, noisy) | Greedy reward / steps | Learned at step | Train redundant | Train noisy |
|---|---|---|---|---|
| default (no penalties) | 189 / 7 | 25,954 ± 6,149 | 59.8% ± 10.7 | 14.0% ± 2.1 |
| (0.5, 1.5) | 189 / 7 | 14,800 ± 2,842 | 47.1% ± 9.7 | 10.0% ± 1.1 |
| **(1, 3)** | 189 / 7 | 12,440 ± 1,120 | 40.1% ± 5.0 | 9.3% ± 0.3 |
| (2, 6) | 189 / 7 | 10,378 ± 1,109 | 43.5% ± 5.0 | 9.5% ± 0.5 |

Every seed of every setting reaches the same greedy result (189 in 7 steps, no redundant or noisy
actions), so the penalties change how fast the agent gets there, not where it ends up. All three
learn 1.8 to 2.5 times as fast as the default reward and waste far fewer actions along the way.

Larger penalties learn a little faster but are less stable late in training. After 38,000 steps,
some seeds fell into 1,000-step episodes (the step limit) in which about 99% of the actions were
redundant: the agent was stuck repeating actions that change nothing. Seeds with such episodes:
0/5 for default, 2/5 for (0.5, 1.5), 1/5 for (1, 3), and 4/5 for (2, 6). The saved networks come
from before these dips, so greedy results are unaffected. We kept (1, 3), the sizes chosen before
any runs, as the most stable shaped setting.

The noisy share has a floor set by exploration: in the first 25,000 steps, while epsilon falls
from 1.0 to 0.05, every shaped setting sits at about 16 to 17% noisy, whatever the noisy penalty
(default: 23.6%). The random moves of epsilon-greedy cause most of that; the penalty can only
remove the noise coming from the agent's own choices.

## Results across scenarios

5 seeds per row, shaped with penalties (1, 3). *Solved* counts the seeds whose greedy episodes
reach the goal; *greedy reward / steps* is over those seeds. *Learned at step* is over the seeds
that learned (mean ± std), with the rest counted as "never". *Train redundant / noisy* is over all
5 seeds, so seeds that never learned, which spend nearly all of training stuck, push them up.

| Scenario | Reward | Solved | Greedy reward / steps | Learned at step | Train redundant | Train noisy |
|---|---|---|---|---|---|---|
| tiny | default | 5/5 | 194 / 6 | 4,901 ± 2,501 | 44.4% ± 6.9 | 2.6% ± 0.6 |
| | sparse | 5/5 | 194 / 6 | 4,730 ± 625 | 46.5% ± 5.6 | 2.9% ± 0.4 |
| | shaped | 5/5 | 194 / 6 | 3,435 ± 292 | 43.7% ± 6.9 | 1.6% ± 0.4 |
| tiny-hard | default | 5/5 | 192 / 5 | 6,697 ± 852 | 31.2% ± 1.3 | 10.1% ± 0.3 |
| | sparse | 5/5 | 192 / 5 | 4,406 ± 495 | 31.8% ± 5.5 | 10.8% ± 1.5 |
| | shaped | 5/5 | 192 / 5 | 5,335 ± 540 | 29.9% ± 0.9 | 9.7% ± 0.2 |
| tiny-small | default | 5/5 | 189 / 7 | 25,954 ± 6,149 | 59.8% ± 10.7 | 14.0% ± 2.1 |
| | sparse | 5/5 | 189 / 7 | 15,994 ± 7,644 | 51.5% ± 8.9 | 14.9% ± 2.6 |
| | shaped | 5/5 | 189 / 7 | 12,440 ± 1,120 | 40.1% ± 5.0 | 9.3% ± 0.3 |
| small-linear | default | 4/5 | 181 / 12 | 156,544 ± 15,872 (1 never) | 61.8% ± 18.3 | 17.7% ± 4.5 |
| | sparse | 2/5 | 179 / 12 | 106,516 ± 24,948 (3 never) | 74.2% ± 28.4 | 26.2% ± 10.7 |
| | shaped | 4/5 | 181 / 12 | 83,470 ± 1,648 (1 never) | 43.2% ± 26.5 | 9.8% ± 0.1 |
| medium | default | 5/5 | 186 / 7 | 91,365 ± 8,237 | 27.8% ± 0.6 | 12.0% ± 0.2 |
| | sparse | 4/5 | 186 / 7 | 90,441 ± 10,753 (1 never) | 41.9% ± 28.2 | 18.1% ± 11.9 |
| | shaped | 5/5 | 186 / 7 | 87,507 ± 2,851 | 26.8% ± 0.1 | 11.8% ± 0.0 |

What the results show:

- **The final attacker is the same.** Every seed that solved its network ends on a path with the
  same length and reward whatever reward it trained on, with no redundant or noisy actions in
  greedy play, as #18 expected. The one difference: on small-linear, sparse's path costs 2 more.
  It exploits host (2, 0) with `e_ssh` (cost 3) where default and shaped use `e_ftp` (cost 1).
  Without action costs in its reward, sparse has no reason to prefer the cheaper exploit.
- **Shaped is the quietest learner.** It has the lowest share of redundant actions and of noisy
  actions during training on all five scenarios. The gap is large on tiny-small (9.3% noisy
  against 14.0% for default, 40.1% redundant against 59.8%) and small-linear (9.8% against 17.7%
  noisy), and small elsewhere: on tiny and tiny-hard the redundant shares are within noise, and on
  medium noisy is 11.8% against 12.0%. On medium both learn the path early relative to the
  exploration schedule (they sit at the learned-at floor), so most of their training noise comes
  from random moves.
- **Shaped learns fastest on most networks.** It needs about half the training steps of default on
  tiny-small and small-linear (a lower bound on small-linear, where it reaches the floor), 30% fewer
  on tiny, and 20% fewer on tiny-hard, and it varies much less across seeds. On medium every mode
  sits at the floor, so this metric can't separate them there.
- **Sparse is less reliable on bigger networks.** It solved every seed of the three small networks,
  and learned faster than default on tiny-hard and tiny-small (fastest of all on tiny-hard). But it
  solved only 2/5 seeds on small-linear and 4/5 on medium, against 4/5 and 5/5 for default and
  shaped. Its failed seeds were stuck for almost all of training: 96 to 98% of their training
  actions were redundant. With no per-step cost, a sparse agent gets no signal at all until it
  reaches the goal.
- **small-linear seed 3 fails with every reward**, so that failure comes from the seed, not the
  reward.

**Answer to the question.** The shaped reward produces a quieter, more efficient attacker while it
learns: the fewest redundant and noisy actions on every network (by a wide margin on tiny-small
and small-linear), faster learning on most, and the same final attack as the default reward. Compared with sparse, it is also much more reliable on the
larger networks. Once trained, though, all three reach equally short, quiet paths (apart from
sparse's costlier exploit on small-linear), so the benefit of shaping is in how the agent learns,
not in where it ends up.

## Reproducing

On one machine, training is deterministic: the same config, reward, and seed give the same run
(other hardware may round differently). The results table is 75 runs: about four hours one at a
time on a laptop, or about two running four at a time.

```bash
# The results table: every scenario, reward, and seed, then one evaluation per scenario and reward
for cfg in tiny tiny-hard tiny-small small-linear medium; do
  for reward in default sparse shaped; do
    for seed in 0 1 2 3 4; do
      python scripts/train.py --config configs/$cfg.yml --reward $reward --seed $seed
    done
    python scripts/evaluate.py --config configs/$cfg.yml --reward $reward
  done
done

# Penalty variants need their own --name, since the run name doesn't include the penalties
python scripts/train.py --config configs/tiny-small.yml --reward shaped \
    --redundant-penalty 2 --noisy-penalty 6 --name tiny-small-p2 --seed 0

# Evaluate all 5 seeds of one mode: prints the table and saves results/eval/<group>.csv
python scripts/evaluate.py --config configs/tiny-small.yml --reward shaped
python scripts/evaluate.py --config configs/tiny-small.yml --reward shaped --name tiny-small-p2

# Training curves of the three rewards on one chart: reward, steps, and redundant and noisy
# actions, averaged over the 5 seeds. Saves results/comparison_tiny-small.png
python scripts/compare_runs.py --config tiny-small --groups ddqn_default ddqn_sparse ddqn_shaped
```
