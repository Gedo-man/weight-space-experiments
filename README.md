# Weight-space experiments

**Live website:** https://gedo-man.github.io/weight-space-experiments/

Experiments on reading and writing neural network weights with language models. Each experiment has its own folder.

| Folder | Contents |
|---|---|
| [lm-understand-replication](lm-understand-replication/README.md) | Runner and guide for repeating the experiments in [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs) |

## Replication status

Run on 2026-12-11 with `gpt-6-astra` through the Codex CLI. 18 cases were started and 6 completed. The other 12 did not complete and have no answers.

| Case | Model's answer | Confidence |
|---|---|---:|
| Game: Breakout | Breakout | 94% |
| Game: Freeway | Frogger (counts as Freeway under the original scoring rule) | 95% |
| Game: Pac-Man | Pac-Man | 96% |
| Game: Pong | Pong | 94% |
| Shape: circle | Circle or oval, drawn as an outline | 78% |
| Shape: square | Square or rectangle, drawn as an outline | 65% |

Answers are in `lm-understand-replication/runs/`.

## Credit

The original experiments, prompts and networks are by the authors of RikiyaT/lm_understand-logs. Their license is in [LICENSE-lm_understand-logs](lm-understand-replication/LICENSE-lm_understand-logs).
