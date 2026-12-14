"""AlphaZero on tic-tac-toe, validated against an opponent that plays random legal moves.

A sanity check that training works end to end: small and fast enough to train on a
CPU in a minute or two, and the trained agent should soon win most games against
the random player and lose none. Validation games search with `--test-iterations` MCTS
simulations per move, by default as many as self-play does. The network still
matters at that budget: with an untrained network, search alone loses about 6% of
its games. `--test-iterations 1` plays the move the network likes best, testing
what the network learned with no search at all.

Self-play plays a uniformly random move `--random-move-prob` of the time (still
training on the search's visit counts; not part of AlphaZero, which explores with
root noise alone). Without it, self-play settles into the same
few drawn games as the network sharpens, rarely reaches the positions a random
opponent's blunders create, and the agent keeps losing some of its games.

    uv run examples/tic_tac_toe.py
    uv run examples/tic_tac_toe.py --monitor

With --monitor the run logs to slick's seaglass server ($SEAGLASS_URL, set in a slick task;
--monitor URL for another; --log-dir DIR writes its metrics, status and config as files in DIR
instead). See examples/othello.py for a walk-through of each component.
"""

import argparse
import tempfile
from typing import cast

import equinox as eqx
import jax
import optax
import pgx

from core.evaluators.alphazero import AlphaZero
from core.evaluators.evaluation_fns import make_nn_eval_fn
from core.evaluators.mcts.action_selection import PUCTSelector
from core.evaluators.mcts.mcts import MCTS
from core.evaluators.random_evaluator import RandomEvaluator
from core.memory.replay_memory import EpisodeReplayBuffer
from core.monitoring import DEFAULT_URL, Monitor, RunDirMonitor
from core.networks.azresnet import AZResnet, AZResnetConfig
from core.training.exploration import Exploration
from core.training.loss_fns import az_default_loss_fn
from core.training.train import Trainer, weight_decay_mask
from core.training.validation import TwoPlayerValidator
from core.types import StepMetadata

env = pgx.make("tic_tac_toe")

# a game lasts at most one move per square
MAX_STEPS = 9
# MCTS simulations per self-play move
SELFPLAY_ITERATIONS = 32


def step_fn(state, action):
    state = env.step(state, action)
    return state, metadata(state)


def init_fn(key):
    state = env.init(key)
    return state, metadata(state)


def metadata(state) -> StepMetadata:
    return StepMetadata(
        rewards=state.rewards,
        action_mask=state.legal_action_mask,
        terminated=state.terminated,
        cur_player_id=state.current_player,
        step=state._step_count,
    )


def state_to_nn_input(state):
    return state.observation


def main():
    parser = argparse.ArgumentParser(
        description="AlphaZero on tic-tac-toe, validated against a random player."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument(
        "--validate-every",
        type=int,
        default=5,
        help="epochs between validation games against the random player",
    )
    parser.add_argument(
        "--test-iterations",
        type=int,
        default=SELFPLAY_ITERATIONS,
        help="MCTS simulations per move in validation games; 1 plays the network's "
        "favourite move",
    )
    parser.add_argument(
        "--random-move-prob",
        type=float,
        default=0.3,
        help="probability that a self-play move is uniformly random, to keep self-play varied",
    )
    logs = parser.add_mutually_exclusive_group()
    logs.add_argument(
        "--monitor",
        nargs="?",
        const=DEFAULT_URL,
        default=None,
        metavar="URL",
        help=f"log to a seaglass server (default {DEFAULT_URL}: $SEAGLASS_URL, else slick's)",
    )
    logs.add_argument(
        "--log-dir",
        default=None,
        metavar="DIR",
        help="log the run as files in DIR: metrics.jsonl, status and config.json "
        "(see core/monitoring/run_dir.py)",
    )
    parser.add_argument(
        "--notes",
        default=None,
        help="what the run is testing and why, shown on its seaglass page (else $SEAGLASS_NOTES)",
    )
    args = parser.parse_args()

    resnet, resnet_state = eqx.nn.make_with_state(AZResnet)(
        AZResnetConfig(
            policy_head_out_size=env.num_actions,
            num_blocks=2,
            num_channels=16,
        ),
        # pgx types observation_shape as Tuple[int, ...]; for board games it's (height, width, channels)
        cast(tuple[int, int, int], env.observation_shape),
        key=jax.random.PRNGKey(args.seed),
    )
    eval_fn = make_nn_eval_fn(resnet, state_to_nn_input)

    # self-play samples moves in proportion to visit counts, to explore
    evaluator = AlphaZero(MCTS)(
        eval_fn=eval_fn,
        num_iterations=SELFPLAY_ITERATIONS,
        max_nodes=SELFPLAY_ITERATIONS + 8,
        branching_factor=env.num_actions,
        action_selector=PUCTSelector(),
        temperature=1.0,
    )
    # validation games play the most-visited move, without the Dirichlet noise AlphaZero
    # mixes into the root policy to explore: they measure the agent, not its exploration
    evaluator_test = AlphaZero(MCTS)(
        eval_fn=eval_fn,
        num_iterations=args.test_iterations,
        max_nodes=args.test_iterations + 8,
        branching_factor=env.num_actions,
        action_selector=PUCTSelector(),
        temperature=0.0,
        dirichlet_epsilon=0.0,
    )

    trainer = Trainer(
        batch_size=64,
        train_batch_size=256,
        collection_steps_per_epoch=MAX_STEPS,
        train_steps_per_epoch=8,
        nn=resnet,
        nn_state=resnet_state,
        loss_fn=az_default_loss_fn,
        # weight decay on the network's weights, not its biases or BatchNorm
        optimizer=optax.inject_hyperparams(optax.adamw, static_args=("mask",))(
            learning_rate=3e-3, weight_decay=0.5, mask=weight_decay_mask
        ),
        evaluator=evaluator,
        # the search's visit counts stay the policy target; only the move played changes
        exploration=Exploration(random_move_prob=args.random_move_prob),
        memory_buffer=EpisodeReplayBuffer(capacity=64),
        max_episode_steps=MAX_STEPS,
        env_step_fn=step_fn,
        env_init_fn=init_fn,
        state_to_nn_input_fn=state_to_nn_input,
        # the same 512 games every time, each player moving first in half of them
        validators=[
            TwoPlayerValidator(
                evaluator_test,
                RandomEvaluator(),
                step_fn,
                init_fn,
                MAX_STEPS,
                num_episodes=512,
                name="random",
            )
        ],
        validate_every=args.validate_every,
        monitor=RunDirMonitor(args.log_dir)
        if args.log_dir
        else Monitor(args.monitor, project="tic_tac_toe", notes=args.notes)
        if args.monitor
        else None,
        # a fresh directory each run
        ckpt_dir=tempfile.mkdtemp(prefix="turbozero-tic-tac-toe-"),
        extra_config={"args": vars(args)},
    )
    trainer.train_loop(seed=args.seed, num_epochs=args.epochs)


if __name__ == "__main__":
    main()
