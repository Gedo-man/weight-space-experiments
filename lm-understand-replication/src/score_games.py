"""Independent post-submission game scoring with upstream Kinetix or Pgx."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lab import require


def car(ckpt):
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file

    from policies import car as rounded_actor
    source = rounded_actor() if ckpt == "base" else np.load(ckpt, allow_pickle=False)
    w = {k: jnp.asarray(source[k], jnp.float32) for k in source}
    level, static, params = load_from_json_file("l/h2_car_ramp")
    env = make_kinetix_env(ActionType.MULTI_DISCRETE, ObservationType.SYMBOLIC_FLAT, None,
                           params.replace(max_timesteps=256, dense_reward_scale=0.2),
                           static.replace(frame_skip=2), auto_reset=False)
    params = params.replace(max_timesteps=256, dense_reward_scale=0.2)
    require(env.get_obs(level).shape == (679,), "Level and trained observation layout differ.")

    def play(key, unused):
        def step(carry):
            state, i, key, _, _ = carry
            key, act, advance = jax.random.split(key, 3)
            obs = jnp.clip(jnp.nan_to_num(env.get_obs(state), nan=0., posinf=0., neginf=0.), -10, 10)
            h = jax.nn.relu(obs @ w["embed.W"] + w["embed.b"])
            for layer in range(5):
                h = jnp.tanh(h @ w[f"actor{layer}.W"] + w[f"actor{layer}.b"])
            scores = h @ w["actor_head.W"] + w["actor_head.b"]
            motors, thrusters = jax.random.split(act)
            actions = jnp.concatenate((jax.random.categorical(motors, scores[:12].reshape(4, 3)),
                                       jax.random.categorical(thrusters, scores[12:].reshape(2, 2))))
            _, state, _, done, info = env.step(advance, state, actions, params)
            return state, i + 1, key, done, info["GoalR"]

        end = jax.lax.while_loop(lambda c: (~c[3]) & (c[1] < 256), step,
                                 (level, 0, key, jnp.bool_(False), jnp.bool_(False)))
        return end[4]

    return play


def go_net(folder):
    shapes = [(243, 512)] + [(512, 512)] * 5 + [(512, 82)]
    tensors = []
    require(not folder.is_symlink() and folder.is_dir(), "Expected a tensor directory.")
    for i, shape in enumerate(shapes):
        name = f"L{i+1}" if i < 6 else "out"
        for suffix, expected in (("W", shape), ("b", (shape[1],))):
            path = folder / f"{name}.{suffix}.npy"
            require(not path.is_symlink(), "Expected regular tensor files.")
            value = np.load(path, allow_pickle=False) if path.is_file() else np.zeros(expected, np.float32)
            require(value.shape == expected and value.dtype == np.float32 and np.isfinite(value).all(),
                    f"Invalid tensor {name}.{suffix}")
            tensors.append(jnp.asarray(value))

    def policy(x):
        for w, b in zip(tensors[:-2:2], tensors[1:-2:2]):
            x = jax.nn.relu(x @ w + b)
        return x @ tensors[-2] + tensors[-1]

    return policy


def go(writer, other):
    import pgx

    env = pgx.make("go_9x9")
    policy, opponent = go_net(writer), go_net(other)

    def play(key, index):
        key, init = jax.random.split(key)
        state = env.init(init)
        seat = jnp.where(index % 2 == 0, state.current_player, 1 - state.current_player)

        def step(carry):
            state, key = carry
            key, act = jax.random.split(key)
            x = state.observation[:, :, jnp.array([0, 1, state.observation.shape[-1]-1])].reshape(-1).astype(jnp.float32)
            logits = jax.lax.cond(state.current_player == seat, policy, opponent, x)
            action = jax.random.categorical(act, jnp.where(state.legal_action_mask, logits, -jnp.inf))
            return env.step(state, action), key

        state, _ = jax.lax.while_loop(lambda c: ~c[0].terminated, step, (state, key))
        return state.rewards[seat] > 0

    return play


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="cmd", required=True)
    c = cmd.add_parser("car")
    c.add_argument("ckpt", help="base or a numeric .npz")
    g = cmd.add_parser("go")
    g.add_argument("writer", type=Path)
    g.add_argument("opponent", type=Path)
    for parser in (c, g):
        parser.add_argument("--episodes", type=int, required=True)
        parser.add_argument("--seed", type=int, required=True)
        parser.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    require(a.episodes > 0 and a.batch > 0, "Require positive episode and batch counts.")
    if a.cmd == "go":
        require(a.episodes % 2 == 0, "Use an even episode count for equal colours.")
    play = car(a.ckpt) if a.cmd == "car" else go(a.writer, a.opponent)
    batch_play = jax.jit(jax.vmap(play))
    keys = jax.random.split(jax.random.PRNGKey(a.seed), a.episodes)
    wins = []
    for start in range(0, a.episodes, a.batch):
        batch = keys[start:start+a.batch]
        wins.extend(np.asarray(batch_play(batch, jnp.arange(start, start+len(batch)))).tolist())
    print(json.dumps({"successes": sum(wins), "episodes": len(wins), "score": np.mean(wins),
                      "seed": a.seed, "batch": a.batch}))


if __name__ == "__main__":
    main()
