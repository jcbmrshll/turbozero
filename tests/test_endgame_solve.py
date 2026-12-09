"""Exact endgame labels in self-play (core.training.endgame_solve), through a `Trainer`'s
collection and labelling.

Uses `make_fixed_length_env` (see conftest), whose games end after exactly `length` moves, and a
fake solver: the player to move at the stopped position wins."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from core.training.endgame_solve import EndgameSolve

LENGTH = 6
# games stop before their 4th move: 4 positions stored, the stopped one included
STOP = 3
# a position's depth: TOP at a game's start, falling a step a move
TOP = 8
SOLVE = TOP - STOP
# stop depths: at the solve point, or at the game's end
AT_SOLVE = (SOLVE, SOLVE)
END = (0, 0)


def mover_wins(positions):
    """The fake solver: the player to move at each stopped position wins."""
    player = np.asarray(positions.current_player)
    results = np.full((len(player), 2), -1.0, dtype=np.float32)
    results[np.arange(len(player)), player] = 1.0
    return {"reward": results}


def by_step(positions):
    """A fake solver whose result says which position was solved: step / 16 for player 0."""
    step = np.asarray(positions.step, dtype=np.float32) / 16
    return {"reward": np.stack([step, -step], axis=-1)}


def endgame_solve(
    slots=4,
    stop=AT_SOLVE,
    balance_parity=False,
    past_labels="exact",
    solve_fn=mover_wins,
    top=TOP,
    solve_depth=SOLVE,
):
    return EndgameSolve(
        depth_fn=lambda state: top - state.step,
        solve_depth=solve_depth,
        solve_fn=solve_fn,
        slots=slots,
        stop_depths=stop,
        balance_parity=balance_parity,
        past_labels=past_labels,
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
    np.testing.assert_array_equal(solved.solves["reward"], [[-1.0, 1.0]] * 2)
    # by slot: the 2nd game's in slot 1, the 3rd's in slot 0
    np.testing.assert_array_equal(solved.results["reward"][0], [[-1.0, 1.0]] * 2)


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


def test_past_the_solve_point_each_stored_position_is_solved_on_its_own(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, rewards=(1.0, -1.0))
    collect = collector(make_collector, env, scripted, tmp_path, slots=8, stop=END)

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
    collect = collector(make_collector, env, scripted, tmp_path, slots=1, stop=END)

    state = collect(STOP + 2)

    # the solve point took the only slot; the next position is dropped, and a new game started
    np.testing.assert_array_equal(state.pending.added, [1])
    np.testing.assert_array_equal(
        state.pending.entry_solve[0, : STOP + 2], [0] * (STOP + 1) + [-1]
    )
    np.testing.assert_array_equal(state.metadata.step, [0])
    state = solve_and_label(collect.trainer, state)
    np.testing.assert_array_equal(sampleable(state), np.arange(STOP + 1))


def at_step(env, step):
    position, _ = env.init_fn(jax.random.PRNGKey(0))
    return jax.tree.map(lambda x: x + step, position)


def moves_at(solve, pending, position, stored=True, n=4000):
    keys = jax.random.split(jax.random.PRNGKey(1), n)
    return jax.vmap(
        lambda k: solve.move(k, pending, position, jnp.array(True), jnp.array(stored))
    )(keys)


@pytest.mark.parametrize(
    "stop, depths",
    [((12, 6), range(7, 13)), ((12, 0), range(1, 13)), ((5, 5), [5]), ((0, 0), [0])],
)
def test_stop_depths_are_uniform_from_low_plus_one_to_high(stop, depths):
    solve = endgame_solve(stop=stop)
    keys = jax.random.split(jax.random.PRNGKey(0), 12000)

    drawn = np.asarray(jax.vmap(solve.draw_stop_depth)(keys))

    assert set(drawn) == set(depths)
    counts = np.bincount(drawn, minlength=max(depths) + 1)[list(depths)]
    assert np.all(np.abs(counts / len(drawn) - 1 / len(depths)) < 0.02)
    if len(depths) % 2 == 0:
        # as many stops at even depths as at odd ones
        assert abs(float((drawn % 2).mean()) - 0.5) < 0.02


def test_past_the_solve_point_a_game_stops_at_its_stop_depth(fixed_length_env):
    env = fixed_length_env(length=LENGTH)
    solve = endgame_solve(stop=(SOLVE - 1, SOLVE - 3))
    past = replace(solve.init(at_step(env, 0), 16), past=jnp.array(True))

    for stop_depth in (SOLVE - 2, SOLVE - 1):
        game = replace(past, stop_depth=jnp.array(stop_depth))
        for step in range(STOP + 1, TOP):
            moves = moves_at(solve, game, at_step(env, step), n=4)
            assert bool(moves.end.all()) is (TOP - step <= stop_depth)
            np.testing.assert_array_equal(moves.stop_depth, stop_depth)


def test_reaching_the_solve_point_draws_the_stop_depth(fixed_length_env):
    env = fixed_length_env(length=LENGTH)
    solve = endgame_solve(stop=(SOLVE, SOLVE - 2))
    fresh = solve.init(at_step(env, 0), 16)

    moves = moves_at(solve, fresh, at_step(env, STOP))

    assert set(np.asarray(moves.stop_depth)) == {SOLVE - 1, SOLVE}
    # a game stops at its solve point if its stop depth is the solve point's
    np.testing.assert_array_equal(moves.end, moves.stop_depth == SOLVE)
    assert moves.first.all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"slots": 0},
        {"stop": (2, 3)},
        {"stop": (3, -1)},
        {"past_labels": "played"},
    ],
)
def test_settings_out_of_range_are_rejected(kwargs):
    with pytest.raises(ValueError):
        endgame_solve(**kwargs)


def test_the_config_says_where_games_stop_and_how_they_are_labelled():
    config = endgame_solve(
        stop=(12, 6), balance_parity=True, past_labels="outcome"
    ).get_config()
    assert config == {
        "slots": 4,
        "solve_depth": SOLVE,
        "stop_depths": [12, 6],
        "balance_parity": True,
        "past_labels": "outcome",
    }


@pytest.mark.parametrize("stop", [AT_SOLVE, END])
@pytest.mark.parametrize("past_labels", ["exact", "outcome"])
def test_balance_parity_moves_half_of_solve_points_to_the_next_position(
    fixed_length_env, stop, past_labels
):
    env = fixed_length_env(length=LENGTH)
    solve = endgame_solve(stop=stop, balance_parity=True, past_labels=past_labels)
    fresh = solve.init(at_step(env, 0), 16)

    moves = moves_at(solve, fresh, at_step(env, STOP))

    assert abs(float(moves.defer.mean()) - 0.5) < 0.03
    assert moves.first.all()
    defer = np.asarray(moves.defer)
    # a deferred solve point is a solve of its own, and the game never stops before it
    assert moves.split[defer].all()
    assert not moves.end[defer].any()
    # the position reaching the solve depth is solved on its own with exact labels
    np.testing.assert_array_equal(moves.solve[defer], past_labels == "exact")
    if stop == AT_SOLVE:
        # undeferred, the solve point is the position's own solve, and the game stops
        assert not moves.split[~defer].any()
        assert moves.solve[~defer].all() and moves.end[~defer].all()


def test_two_solves_at_once_need_two_slots(fixed_length_env):
    env = fixed_length_env(length=LENGTH)
    solve = endgame_solve(slots=4, balance_parity=True)
    one_left = replace(
        solve.init(at_step(env, 0), 16), added=jnp.array(3, dtype=jnp.int32)
    )

    moves = moves_at(solve, one_left, at_step(env, STOP))
    defer = np.asarray(moves.defer)

    # the solve point takes the last slot; a position needing its own solve too is dropped,
    # and the game ends there
    assert moves.first.all() and defer.any() and (~defer).any()
    assert not moves.solve[defer].any()
    assert moves.drop[defer].all() and moves.end[defer].all()
    np.testing.assert_array_equal(moves.missed, defer.astype(int))


def collect_and_label(collect, cycles):
    """Self-play of `cycles` cycles, each followed by solving and labelling what waits; yields
    each cycle's state."""
    trainer = collect.trainer
    state = trainer.init_collection_state(jax.random.PRNGKey(0))
    for i in range(cycles):
        state = collect.step(jax.random.split(jax.random.PRNGKey(i), 1), state)
        state = solve_and_label(trainer, state)
        yield state


def labelled_entries(state):
    """The sampleable entries' steps and player 0's labels."""
    entries = sampleable(state)
    buffer = state.buffer_state.buffer
    steps = np.rint(np.asarray(buffer.observation_nn[0, entries, 0])).astype(int)
    return steps, np.asarray(buffer.reward[0, entries, 0])


# a longer game for stops past the solve point: it ends at depth 0
LONG = TOP


@pytest.mark.parametrize("balance_parity", [False, True])
def test_exact_labels_give_every_position_from_the_solve_depth_its_own_result(
    fixed_length_env, make_collector, scripted, tmp_path, balance_parity
):
    env = fixed_length_env(length=LONG, rewards=(1.0, -1.0))
    collect = collector(
        make_collector, env, scripted, tmp_path, slots=32, stop=(SOLVE - 1, 1),
        balance_parity=balance_parity, solve_fn=by_step,
    )  # fmt: skip

    pre = set()
    for state in collect_and_label(collect, 80):
        steps, labels = labelled_entries(state)
        past = steps >= STOP
        # from the solve depth on, each its own result
        np.testing.assert_allclose(labels[past], steps[past] / 16)
        # before it, the solve point's: the position reaching the solve depth, or the next
        pre |= set(np.rint(labels[~past] * 16).astype(int))
    assert pre == ({STOP, STOP + 1} if balance_parity else {STOP})


@pytest.mark.parametrize("balance_parity", [False, True])
def test_outcome_labels_give_positions_from_the_solve_depth_the_result_at_the_stop(
    fixed_length_env, make_collector, scripted, tmp_path, balance_parity
):
    env = fixed_length_env(length=LONG, rewards=(1.0, -1.0))
    stop = (SOLVE - 1, 1)
    collect = collector(
        make_collector, env, scripted, tmp_path, slots=32, stop=stop,
        balance_parity=balance_parity, past_labels="outcome", solve_fn=by_step,
    )  # fmt: skip

    pre, past_labels = set(), set()
    for state in collect_and_label(collect, 80):
        trainer_solves = state.pending.added - state.pending.labelled
        np.testing.assert_array_equal(trainer_solves, 0)
        steps, labels = labelled_entries(state)
        past = steps >= STOP
        solved = np.rint(labels * 16).astype(int)
        # from the solve depth on, the stop's: at least as deep as the position, and at a stop
        # depth
        assert np.all(solved[past] >= steps[past])
        assert set(TOP - solved[past]) <= set(range(stop[1] + 1, stop[0] + 1))
        past_labels |= set(solved[past])
        pre |= set(solved[~past])
    assert past_labels == {TOP - d for d in range(stop[1] + 1, stop[0] + 1)}
    assert pre == ({STOP, STOP + 1} if balance_parity else {STOP})


@pytest.mark.parametrize("past_labels", ["exact", "outcome"])
def test_the_solve_depth_and_the_next_are_labelled_alike_with_balanced_parity(
    fixed_length_env, make_collector, scripted, tmp_path, past_labels
):
    # the solve point is at STOP or STOP + 1; positions at both are labelled as past it, never
    # by the solve point's solve, which labels only those before STOP
    env = fixed_length_env(length=LONG, rewards=(1.0, -1.0))
    collect = collector(
        make_collector, env, scripted, tmp_path, slots=32, stop=(SOLVE - 2, 1),
        balance_parity=True, past_labels=past_labels, solve_fn=by_step,
    )  # fmt: skip

    labels_at = {STOP: set(), STOP + 1: set()}
    for state in collect_and_label(collect, 80):
        steps, labels = labelled_entries(state)
        for step in labels_at:
            labels_at[step] |= set(np.rint(labels[steps == step] * 16).astype(int))

    if past_labels == "exact":
        assert labels_at == {STOP: {STOP}, STOP + 1: {STOP + 1}}
    else:
        # the stop's result, the same stops for both
        assert labels_at[STOP] == labels_at[STOP + 1]
        assert min(labels_at[STOP]) > STOP + 1


@pytest.mark.parametrize("past_labels", ["exact", "outcome"])
@pytest.mark.parametrize("balance_parity", [False, True])
def test_a_game_ending_as_it_reaches_its_solve_point_counts_once(
    fixed_length_env, make_collector, scripted, tmp_path, past_labels, balance_parity
):
    # the move from the position reaching the solve depth ends the game: it counts as an
    # episode when its solve point is labelled, not also as it ends
    env = fixed_length_env(length=STOP + 1, rewards=(1.0, -1.0))
    collect = collector(
        make_collector, env, scripted, tmp_path, slots=32, stop=END,
        balance_parity=balance_parity, past_labels=past_labels, solve_fn=by_step,
    )  # fmt: skip
    games = 12

    state = collect(games * (STOP + 1))

    np.testing.assert_array_equal(state.episodes, [0])
    state = solve_and_label(collect.trainer, state)
    np.testing.assert_array_equal(state.episodes, [games])
    steps, labels = labelled_entries(state)
    # a deferred solve point whose game ended is the position reaching the solve depth
    np.testing.assert_allclose(labels[steps < STOP], STOP / 16)
    if past_labels == "exact":
        np.testing.assert_allclose(labels[steps == STOP], STOP / 16)
    else:
        np.testing.assert_allclose(labels[steps == STOP], 1.0)


def test_outcome_labels_without_a_stop_take_the_played_result(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, rewards=(1.0, -1.0))
    collect = collector(
        make_collector, env, scripted, tmp_path, slots=4, stop=END,
        past_labels="outcome", solve_fn=by_step,
    )  # fmt: skip

    state = collect(LENGTH)

    pending = state.pending
    # only the solve point is solved, labelling the positions before it
    np.testing.assert_array_equal(pending.added, [1])
    np.testing.assert_array_equal(pending.whole[0, :1], [True])
    np.testing.assert_array_equal(
        pending.entry_solve[0, :LENGTH], [0] * STOP + [-1] * (LENGTH - STOP)
    )
    # the positions from it on have the played result already; those before it wait
    np.testing.assert_array_equal(sampleable(state), np.arange(STOP, LENGTH))
    np.testing.assert_array_equal(
        state.buffer_state.buffer.reward[0, STOP:LENGTH],
        [[1.0, -1.0]] * (LENGTH - STOP),
    )
    # the game counts when its solve point is labelled
    np.testing.assert_array_equal(state.episodes, [0])

    state = solve_and_label(collect.trainer, state)

    np.testing.assert_array_equal(sampleable(state), np.arange(LENGTH))
    np.testing.assert_allclose(
        state.buffer_state.buffer.reward[0, :STOP], [[STOP / 16, -STOP / 16]] * STOP
    )
    np.testing.assert_array_equal(state.episodes, [1])


def test_balance_parity_labels_every_game_once(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, rewards=(1.0, -1.0))
    collect = collector(
        make_collector, env, scripted, tmp_path, slots=64, stop=AT_SOLVE,
        balance_parity=True,
    )  # fmt: skip

    state = collect(80)

    positions, _, _, whole = collect.trainer.endgame_solve.waiting(state.pending)
    steps = np.asarray(positions.step)
    # solve points at STOP and STOP + 1; deferred games also solve STOP on its own
    assert set(steps[whole]) == {STOP, STOP + 1}
    assert set(steps[~whole]) <= {STOP, STOP + 1}
    state = solve_and_label(collect.trainer, state)
    assert int(state.episodes.sum()) == int(whole.sum())


def scored_collector(make_collector, env, scripted, tmp_path, **kwargs):
    """`collector` of a trainer that stores the games' final scores (`score_targets`)."""
    return make_collector(
        env,
        scripted.first_legal,
        max_episode_steps=16,
        ckpt_dir=tmp_path,
        endgame_solve=endgame_solve(**kwargs),
        score_targets=True,
    )


def with_margins(solve_fn, margin=6.0):
    """`solve_fn` that also gives the final scores: `margin` for each winner."""

    def solve(positions):
        solved = solve_fn(positions)
        return {**solved, "score": margin * solved["reward"]}

    return solve


def test_a_game_played_to_its_end_gives_its_positions_its_final_scores(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, scores=(10.0, -10.0))
    collect = make_collector(
        env,
        scripted.first_legal,
        max_episode_steps=16,
        ckpt_dir=tmp_path,
        score_targets=True,
    )
    state = collect(LENGTH)

    buffer = state.buffer_state.buffer
    assert buffer.score is not None
    np.testing.assert_array_equal(buffer.score[0, :LENGTH], [[10.0, -10.0]] * LENGTH)
    # the next game's first position, stored before its end, has no score yet
    state = collect(LENGTH + 1)
    assert np.isnan(np.asarray(state.buffer_state.buffer.score)[0, LENGTH]).all()


def test_an_exact_solve_gives_its_positions_its_final_scores(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, scores=(10.0, -10.0))
    collect = scored_collector(
        make_collector, env, scripted, tmp_path, solve_fn=with_margins(mover_wins)
    )

    state = solve_and_label(collect.trainer, collect(STOP + 1))

    # player 1 is to move at the stop, and wins by 6
    np.testing.assert_array_equal(
        state.buffer_state.buffer.score[0, : STOP + 1], [[-6.0, 6.0]] * (STOP + 1)
    )
    np.testing.assert_array_equal(
        state.buffer_state.buffer.reward[0, : STOP + 1], [[-1.0, 1.0]] * (STOP + 1)
    )


def test_a_result_only_solve_leaves_its_positions_scores_unknown(
    fixed_length_env, make_collector, scripted, tmp_path
):
    env = fixed_length_env(length=LENGTH, scores=(10.0, -10.0))
    collect = scored_collector(make_collector, env, scripted, tmp_path)

    state = solve_and_label(collect.trainer, collect(STOP + 1))

    assert len(sampleable(state)) == STOP + 1
    assert np.isnan(np.asarray(state.buffer_state.buffer.score)[0, : STOP + 1]).all()
