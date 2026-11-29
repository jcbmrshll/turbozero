"""Exact endgame labels in self-play (core.training.endgame_solve), through a `Trainer`'s
collection and labelling.

Uses `make_fixed_length_env` (see conftest), whose games end after exactly `length` moves, and a
fake solver: the player to move at the stopped position wins."""

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.training.endgame_solve import EndgameSolve

LENGTH = 6
# games stop before their 4th move: 4 positions stored, the stopped one included
STOP = 3


def mover_wins(positions):
    """The fake solver: the player to move at each stopped position wins."""
    player = np.asarray(positions.current_player)
    results = np.full((len(player), 2), -1.0, dtype=np.float32)
    results[np.arange(len(player)), player] = 1.0
    return results


def endgame_solve(
    slots=4, play_past=0.0, balance_parity=False, solve_past=True, solve_fn=mover_wins
):
    return EndgameSolve(
        stop_fn=lambda state: state.step >= STOP,
        solve_fn=solve_fn,
        slots=slots,
        play_past=play_past,
        balance_parity=balance_parity,
        solve_past=solve_past,
    )


def collector(make_collector, env, scripted, tmp_path, **kwargs):
    return make_collector(
        env,
        scripted.first_legal,
        max_episode_steps=16,
        ckpt_dir=tmp_path,
        endgame_solve=endgame_solve(**kwargs),
    )


def sampleable(state):
    buffer = state.buffer_state
    return np.flatnonzero(np.asarray(buffer.populated & buffer.has_reward)[0])


def solve_and_label(trainer, state):
    """Solves the games waiting in `state`, then labels them, as the training loop does (with no
    self-play in between)."""
    solved = trainer.endgame_solve.solve(jax.tree.map(np.asarray, state.pending))
    return trainer.label_solved_games(state, solved)


def test_a_game_stops_before_its_move_and_waits_for_its_result(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH)
    state = collector(make_collector, env, scripted, tmp_path)(STOP + 1)

    pending = state.pending
    # the stopped position is kept for the solver, and a new game started
    np.testing.assert_array_equal(pending.added, [1])
    np.testing.assert_array_equal(pending.labelled, [0])
    np.testing.assert_array_equal(pending.positions.step[0, 0], STOP)
    np.testing.assert_array_equal(state.metadata.step, [0])
    # its positions, the stopped one included, wait in the buffer, unsampleable, and it hasn't
    # counted as an episode yet
    assert len(sampleable(state)) == 0
    np.testing.assert_array_equal(pending.entry_solve[0, : STOP + 1], 0)
    np.testing.assert_array_equal(pending.entry_solve[0, STOP + 1 :], -1)
    np.testing.assert_array_equal(state.episodes, [0])


def test_labelling_gives_every_position_the_solved_result(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, rewards=(1.0, -1.0))
    collect = collector(make_collector, env, scripted, tmp_path)

    state = solve_and_label(collect.trainer, collect(STOP + 1))

    # player 1 moves at the stopped position, so wins, though the game played out would be
    # player 0's
    np.testing.assert_array_equal(sampleable(state), np.arange(STOP + 1))
    np.testing.assert_array_equal(
        state.buffer_state.buffer.reward[0, : STOP + 1], [[-1.0, 1.0]] * (STOP + 1)
    )
    np.testing.assert_array_equal(state.pending.labelled, [1])
    np.testing.assert_array_equal(state.pending.entry_solve[0], -1)
    np.testing.assert_array_equal(state.episodes, [1])


def test_only_the_games_solved_are_labelled(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH)
    collect = collector(make_collector, env, scripted, tmp_path)
    trainer = collect.trainer
    # one game stopped when the solve started, another while it ran
    solved = trainer.endgame_solve.solve(
        jax.tree.map(np.asarray, collect(STOP + 1).pending)
    )
    state = collect(2 * (STOP + 1))

    state = trainer.label_solved_games(state, solved)

    np.testing.assert_array_equal(sampleable(state), np.arange(STOP + 1))
    np.testing.assert_array_equal(state.pending.labelled, [1])
    np.testing.assert_array_equal(state.pending.added, [2])
    # the second still waits, and is labelled next time
    state = solve_and_label(trainer, state)
    np.testing.assert_array_equal(sampleable(state), np.arange(2 * (STOP + 1)))


def test_a_solve_reports_each_games_result_from_the_oldest(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH)
    collect = collector(make_collector, env, scripted, tmp_path, slots=2)
    trainer = collect.trainer
    state = solve_and_label(trainer, collect(STOP + 1))
    # the 2nd and 3rd games stop, the 3rd in slot 0 again
    state = collect.step(jax.random.split(jax.random.PRNGKey(9), 1), state)
    for i in range(2 * (STOP + 1) - 1):
        state = collect.step(jax.random.split(jax.random.PRNGKey(10 + i), 1), state)

    solved = trainer.endgame_solve.solve(jax.tree.map(np.asarray, state.pending))

    np.testing.assert_array_equal(solved.counts, [2])
    np.testing.assert_array_equal(solved.solves, [[-1.0, 1.0]] * 2)
    # by slot: the 2nd game's in slot 1, the 3rd's in slot 0
    np.testing.assert_array_equal(solved.results[0], [[-1.0, 1.0]] * 2)


def test_a_game_finding_every_slot_full_plays_on(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, rewards=(1.0, -1.0))
    collect = collector(make_collector, env, scripted, tmp_path, slots=1)

    # the first game stops; the second finds its slot taken and is played to the end
    state = collect(STOP + 1 + LENGTH)

    np.testing.assert_array_equal(state.pending.added, [1])
    np.testing.assert_array_equal(state.episodes, [1])
    np.testing.assert_array_equal(sampleable(state), STOP + 1 + np.arange(LENGTH))
    np.testing.assert_array_equal(
        state.buffer_state.buffer.reward[0, STOP + 1 : STOP + 1 + LENGTH],
        np.tile(env.rewards, (LENGTH, 1)),
    )


def test_a_waiting_game_written_over_is_not_labelled(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH)
    collect = collector(make_collector, env, scripted, tmp_path, slots=8)
    trainer = collect.trainer
    solved = trainer.endgame_solve.solve(
        jax.tree.map(np.asarray, collect(STOP + 1).pending)
    )
    # 5 games of 4 positions in a buffer of 16: the 5th writes over the 1st
    state = collect(5 * (STOP + 1))

    state = trainer.label_solved_games(state, solved)

    assert len(sampleable(state)) == 0
    np.testing.assert_array_equal(state.pending.entry_solve[0, : STOP + 1], 4)


def test_a_resized_buffer_keeps_its_waiting_games(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH)
    collect = collector(make_collector, env, scripted, tmp_path)
    trainer = collect.trainer
    # 2 games waiting, then 2 positions of a game in progress
    state = collect(2 * (STOP + 1) + 2)

    state = trainer.resize_replay_buffer(state, 6)

    # the newest 6 entries, oldest first: the 2nd game, then the game in progress (the 1st is
    # dropped)
    np.testing.assert_array_equal(state.pending.entry_solve[0], [1] * 4 + [-1] * 2)
    state = solve_and_label(trainer, state)
    np.testing.assert_array_equal(sampleable(state), np.arange(4))
    np.testing.assert_array_equal(state.episodes, [2])


# past the solve point: never ending early, a game plays to its end
FOREVER = math.inf


def test_past_the_solve_point_each_stored_position_is_solved_on_its_own(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, rewards=(1.0, -1.0))
    collect = collector(
        make_collector, env, scripted, tmp_path, slots=8, play_past=FOREVER
    )

    state = collect(LENGTH)

    pending = state.pending
    # the solve point's solve, then one for each position past it; the game ended at its end
    np.testing.assert_array_equal(pending.added, [LENGTH - STOP])
    np.testing.assert_array_equal(pending.whole[0, :3], [True, False, False])
    np.testing.assert_array_equal(
        pending.entry_solve[0, :LENGTH], [0] * (STOP + 1) + [1, 2]
    )
    np.testing.assert_array_equal(pending.past, [False])
    # it counts as an episode when its solve point is labelled, not as it ended
    np.testing.assert_array_equal(state.episodes, [0])
    assert len(sampleable(state)) == 0

    state = solve_and_label(collect.trainer, state)

    # the player to move wins each: player 1 at the solve point, then 0, then 1
    np.testing.assert_array_equal(sampleable(state), np.arange(LENGTH))
    np.testing.assert_array_equal(
        state.buffer_state.buffer.reward[0, :LENGTH],
        [[-1.0, 1.0]] * (STOP + 1) + [[1.0, -1.0], [-1.0, 1.0]],
    )
    np.testing.assert_array_equal(state.episodes, [1])


def test_a_solve_past_the_solve_point_finding_no_slot_ends_the_game(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH)
    collect = collector(
        make_collector, env, scripted, tmp_path, slots=1, play_past=FOREVER
    )

    state = collect(STOP + 2)

    # the solve point took the only slot; the next position is dropped, and a new game started
    np.testing.assert_array_equal(state.pending.added, [1])
    np.testing.assert_array_equal(
        state.pending.entry_solve[0, : STOP + 2], [0] * (STOP + 1) + [-1]
    )
    np.testing.assert_array_equal(state.metadata.step, [0])
    state = solve_and_label(collect.trainer, state)
    np.testing.assert_array_equal(sampleable(state), np.arange(STOP + 1))


@pytest.mark.parametrize("play_past", [0.0, 3.0, FOREVER])
def test_past_the_solve_point_a_game_ends_before_each_move_at_one_over_one_plus_the_mean(
    fixed_length_env, play_past
):
    env = fixed_length_env(length=LENGTH)
    solve = endgame_solve(play_past=play_past)
    position, _ = env.init_fn(jax.random.PRNGKey(0))
    position = jax.tree.map(lambda x: x + STOP, position)
    past = replace(solve.init(position, 16), past=jnp.array(True))
    keys = jax.random.split(jax.random.PRNGKey(1), 4000)

    moves = jax.vmap(
        lambda k: solve.move(k, past, position, jnp.array(True), jnp.array(False))
    )(keys)

    assert abs(float(moves.end.mean()) - 1 / (1 + play_past)) < 0.03
    # a position past the solve point that isn't stored needs no solve
    assert not moves.solve.any()


@pytest.mark.parametrize(
    "kwargs",
    [{"slots": 0}, {"play_past": -1.0}, {"play_past": 2.0, "solve_past": False}],
)
def test_settings_out_of_range_are_rejected(kwargs):
    with pytest.raises(ValueError):
        endgame_solve(**kwargs)


def test_a_game_played_to_its_end_says_so_in_the_config():
    cfg_end = endgame_solve(
        play_past=FOREVER, balance_parity=True, solve_past=False
    ).get_config()
    assert cfg_end["play_past"] == "end"
    assert cfg_end["balance_parity"] is True
    assert cfg_end["solve_past"] is False
    cfg_fin = endgame_solve(play_past=2.0).get_config()
    assert cfg_fin["play_past"] == 2.0
    assert cfg_fin["balance_parity"] is False
    assert cfg_fin["solve_past"] is True


@pytest.mark.parametrize("play_past", [0.0, FOREVER])
def test_balance_parity_defers_half_of_solve_points_by_one_move(
    fixed_length_env, play_past
):
    env = fixed_length_env(length=LENGTH)
    solve = endgame_solve(play_past=play_past, balance_parity=True)
    position, _ = env.init_fn(jax.random.PRNGKey(0))
    at_stop = jax.tree.map(lambda x: x + STOP, position)
    fresh = solve.init(position, 16)
    keys = jax.random.split(jax.random.PRNGKey(0), 4000)

    moves = jax.vmap(
        lambda k: solve.move(k, fresh, at_stop, jnp.array(True), jnp.array(True))
    )(keys)

    # half defer (no solve, no end), half solve immediately
    assert abs(float(moves.defer.mean()) - 0.5) < 0.03
    assert np.array_equal(np.asarray(moves.solve), np.asarray(~moves.defer))
    assert np.array_equal(np.asarray(moves.whole), np.asarray(~moves.defer))
    if play_past == 0.0:
        assert np.array_equal(np.asarray(moves.end), np.asarray(~moves.defer))
    else:
        assert not moves.end.any()

    # once deferred, the next move at or past STOP always solves and never defers again
    deferred = replace(fresh, deferred=jnp.array(True))
    at_next = jax.tree.map(lambda x: x + STOP + 1, position)
    next_moves = jax.vmap(
        lambda k: solve.move(k, deferred, at_next, jnp.array(True), jnp.array(True))
    )(keys)
    assert not next_moves.defer.any()
    assert next_moves.solve.all() and next_moves.whole.all()
    if play_past == 0.0:
        assert next_moves.end.all()
    # next_game clears deferred
    reset = solve.next_game(deferred, jnp.array(True))
    assert not bool(reset.deferred)


def test_balance_parity_collects_both_parities_and_labels_cleanly(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, rewards=(1.0, -1.0))
    collect = collector(
        make_collector,
        env,
        scripted,
        tmp_path,
        slots=32,
        play_past=0.0,
        balance_parity=True,
    )
    # ~18 games (each 4 or 5 moves)
    state = collect(80)
    positions, _, _, whole = collect.trainer.endgame_solve.waiting(state.pending)
    assert whole.all()
    steps_solved = list(np.asarray(positions.step).reshape(-1))
    # solve points land on both STOP and STOP + 1
    assert STOP in steps_solved and (STOP + 1) in steps_solved
    assert set(steps_solved) == {STOP, STOP + 1}

    state = solve_and_label(collect.trainer, state)
    assert int(state.episodes.sum()) == len(steps_solved)


def test_balance_parity_deferred_game_terminating_early_gets_terminal_reward(
    fixed_length_env, make_collector, scripted, tmp_path
):
    # STOP == LENGTH - 1: a game deferred at STOP terminates on that move before reaching STOP + 1
    env = fixed_length_env(length=STOP + 1, rewards=(1.0, -1.0))
    solve_fn = lambda positions: np.tile(
        np.array([-1.0, 1.0], np.float32), (len(positions.step), 1)
    )
    collect = collector(
        make_collector,
        env,
        scripted,
        tmp_path,
        slots=32,
        play_past=0.0,
        balance_parity=True,
        solve_fn=solve_fn,
    )
    n_games = 20
    # both deferred (terminated at step STOP+1) and non-deferred (stopped at step STOP) games take
    # exactly STOP + 1 moves
    state = collect(n_games * (STOP + 1))
    natural = int(state.episodes.sum())
    waiting = int(state.pending.added.sum())
    assert natural > 0 and waiting > 0 and natural + waiting == n_games
    assert not bool(state.pending.deferred.any())

    state = solve_and_label(collect.trainer, state)
    assert int(state.episodes.sum()) == n_games


def test_solve_past_false_labels_past_positions_with_played_outcome(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, rewards=(1.0, -1.0))
    # solver returns a distinct value from the terminal reward so we can tell them apart
    exact = np.array([0.25, -0.25], np.float32)
    solve_fn = lambda positions: np.tile(exact, (len(positions.step), 1))
    collect = collector(
        make_collector,
        env,
        scripted,
        tmp_path,
        slots=4,
        play_past=FOREVER,
        solve_past=False,
        solve_fn=solve_fn,
    )

    state = collect(LENGTH)

    pending = state.pending
    # only the solve point itself was queued; past-solve positions were not solved individually
    np.testing.assert_array_equal(pending.added, [1])
    np.testing.assert_array_equal(pending.whole[0, :1], [True])
    np.testing.assert_array_equal(
        pending.entry_solve[0, :LENGTH], [0] * (STOP + 1) + [-1, -1]
    )
    np.testing.assert_array_equal(pending.past, [False])
    # past-solve positions already have the played outcome and are sampleable; pre-solve ones wait
    np.testing.assert_array_equal(sampleable(state), np.arange(STOP + 1, LENGTH))
    np.testing.assert_array_equal(
        state.buffer_state.buffer.reward[0, STOP + 1 : LENGTH],
        [[1.0, -1.0], [1.0, -1.0]],
    )
    # episode isn't counted on termination because its solve point counts it when labelled
    np.testing.assert_array_equal(state.episodes, [0])

    state = solve_and_label(collect.trainer, state)

    np.testing.assert_array_equal(sampleable(state), np.arange(LENGTH))
    np.testing.assert_array_equal(
        state.buffer_state.buffer.reward[0, : STOP + 1],
        np.tile(exact, (STOP + 1, 1)),
    )
    np.testing.assert_array_equal(
        state.buffer_state.buffer.reward[0, STOP + 1 : LENGTH],
        [[1.0, -1.0], [1.0, -1.0]],
    )
    # counted once, not twice
    np.testing.assert_array_equal(state.episodes, [1])
