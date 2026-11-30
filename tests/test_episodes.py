"""Episodes between evaluators."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import ScriptedEvaluator

from turbozero.episodes import play_episodes
from turbozero.evaluators.random_evaluator import RandomEvaluator


def play(env, evaluators, max_steps, num_episodes=16, batch_size=None):
    episodes = partial(
        play_episodes,
        agents=[(evaluator, None) for evaluator in evaluators],
        env_init_fn=env.init_fn,
        env_step_fn=env.step_fn,
        num_episodes=num_episodes,
        max_steps=max_steps,
        batch_size=batch_size,
    )
    return np.asarray(jax.jit(episodes)(jax.random.PRNGKey(0)))


def tic_tac_toe(ttt, first_player):
    """Tic-tac-toe with `first_player` to move first, or a random one per
    episode if None (so the episodes' players to move differ)."""

    def init_fn(key):
        if first_player is None:
            return ttt.init_fn(jax.random.bernoulli(key).astype(jnp.int32))
        return ttt.init_fn(first_player)

    return SimpleNamespace(init_fn=init_fn, step_fn=ttt.step_fn)


@pytest.mark.parametrize("first_player", [1, None])
@pytest.mark.parametrize("winner", [0, 1])
def test_outcomes_are_by_agent(ttt, scripted, winner, first_player):
    # the winner wins from either seat, whichever player id moves first: unlike
    # in an episode decided by who moves first, the outcomes show which agent
    # they're credited to
    evaluators = [scripted.first_legal, scripted.first_legal]
    evaluators[winner] = scripted.beats_first_legal

    outcomes = play(tic_tac_toe(ttt, first_player), evaluators, max_steps=9)

    expected = np.where(np.arange(2) == winner, 1.0, -1.0)
    np.testing.assert_array_equal(outcomes, np.tile(expected, (len(outcomes), 1)))


def test_an_episode_ending_on_its_last_allowed_step_is_scored(
    fixed_length_env, scripted
):
    env = fixed_length_env(length=3)

    outcomes = play(env, [scripted.first_legal] * 2, max_steps=3)

    np.testing.assert_array_equal(outcomes, np.tile(env.rewards, (len(outcomes), 1)))


def test_a_truncated_episode_is_scored_with_its_last_rewards(
    fixed_length_env, scripted
):
    base = fixed_length_env(length=10)

    def step_fn(state, action):
        # every step pays (step, -step)
        state, meta = base.step_fn(state, action)
        rewards = jnp.stack([meta.step, -meta.step]).astype(jnp.float32)
        return state, replace(meta, rewards=rewards)

    env = SimpleNamespace(step_fn=step_fn, init_fn=base.init_fn)

    outcomes = play(env, [scripted.first_legal] * 2, max_steps=4)

    np.testing.assert_array_equal(outcomes, np.tile([4.0, -4.0], (len(outcomes), 1)))


class Follower(ScriptedEvaluator):
    """Plays the square after the last move it was stepped with (0 at first)."""

    def evaluate(self, key, eval_state, env_state, root_metadata, params, env_step_fn):
        output = super().evaluate(
            key, eval_state, env_state, root_metadata, params, env_step_fn
        )
        return replace(output, action=eval_state.last_step + 1)


@pytest.mark.parametrize("first_player", [1, None])
@pytest.mark.parametrize("follower_seat", [0, 1])
def test_every_evaluator_follows_every_move(ttt, scripted, first_player, follower_seat):
    # first_legal against itself plays 0, 1, 2, ... and the first to move wins
    # with 2, 4 and 6; so does a follower that sees every move, from either seat
    evaluators = [scripted.first_legal, scripted.first_legal]
    evaluators[follower_seat] = Follower()

    outcomes = play(tic_tac_toe(ttt, first_player), evaluators, max_steps=9)

    np.testing.assert_array_equal(outcomes, np.tile([1.0, -1.0], (len(outcomes), 1)))


class Sequence(ScriptedEvaluator):
    """Plays `order[k]` on its k-th move, counted by its own evaluations."""

    def evaluate(self, key, eval_state, env_state, root_metadata, params, env_step_fn):
        output = super().evaluate(
            key, eval_state, env_state, root_metadata, params, env_step_fn
        )
        return replace(output, action=jnp.array(self.order)[eval_state.moves])


@pytest.mark.parametrize("first_player", [1, None])
@pytest.mark.parametrize("seat", [0, 1])
def test_each_agent_keeps_the_state_its_evaluation_left(
    ttt, scripted, first_player, seat
):
    # centre, then corners 2 and 6 beat first_legal from either seat, if the
    # agent's move count (its evaluations' state) carries over; without it, it
    # plays the centre again and loses
    evaluators = [scripted.first_legal, scripted.first_legal]
    evaluators[seat] = Sequence(order=(4, 2, 6, 0, 8))

    outcomes = play(tic_tac_toe(ttt, first_player), evaluators, max_steps=9)

    expected = np.where(np.arange(2) == seat, 1.0, -1.0)
    np.testing.assert_array_equal(outcomes, np.tile(expected, (len(outcomes), 1)))


def test_a_single_player_episode(fixed_length_env, scripted):
    base = fixed_length_env(length=3)

    def single(state_and_meta):
        state, meta = state_and_meta
        meta = replace(
            meta,
            cur_player_id=jnp.zeros_like(meta.cur_player_id),
            rewards=meta.rewards[:1],
        )
        return state, meta

    env = SimpleNamespace(
        init_fn=lambda key: single(base.init_fn(key)),
        step_fn=lambda state, action: single(base.step_fn(state, action)),
    )

    outcomes = play(env, [scripted.first_legal], max_steps=5)

    np.testing.assert_array_equal(outcomes, np.ones((len(outcomes), 1)))


def test_batches_play_the_same_episodes(ttt):
    env = tic_tac_toe(ttt, None)
    agents = [RandomEvaluator(), RandomEvaluator()]

    together = play(env, agents, max_steps=9)
    batched = play(env, agents, max_steps=9, batch_size=4)

    np.testing.assert_array_equal(batched, together)
    # random play, so the episodes differ
    assert len(np.unique(together, axis=0)) > 1
