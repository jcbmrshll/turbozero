from collections.abc import Callable
from typing import Any, Literal

import equinox as eqx
import jax

from core.networks.utils import apply_nn, apply_nn_with_outputs, expected_score


def make_nn_eval_fn(
    nn: eqx.Module,
    state_to_nn_input_fn: Callable[[Any], jax.Array],
    *,
    value: Literal["value", "score"] = "value",
) -> Callable[[Any, Any, jax.Array], tuple[jax.Array, jax.Array]]:
    """Creates a leaf evaluation function using a neural network (state, params) -> (policy_logits, value).

    Args:
        nn: The neural network (an equinox module, see core.networks.utils.apply_nn).
            Only its structure is used, the parameters it is evaluated with are passed as `params`.
        state_to_nn_input_fn: A function that converts the state to the input format expected by the neural network.
        value: which head supplies the leaf value: "value" (default, the network's scalar value
            on [-1, 1]) or "score" (the score head's expected final score over `nn.score_bins`,
            e.g. expected disc margin in [-64, 64] for Othello).

    Returns:
        Callable: A function that evaluates the state using the neural network (state, params) -> (policy_logits, value)
            - `params` is (nn_params, nn_state), as the trainer passes them
    """
    if value not in ("value", "score"):
        raise ValueError(f'value must be "value" or "score", got {value!r}')
    static = eqx.filter(nn, eqx.is_inexact_array, inverse=True)

    if value == "score":
        score_bins = getattr(nn, "score_bins", None)
        if score_bins is None:
            raise ValueError(
                'make_nn_eval_fn(..., value="score") requires a network with a score head '
                "(nn.score_bins)"
            )

        def score_eval_fn(state, params, *args):
            nn_params, nn_state = params
            net = eqx.nn.inference_mode(eqx.combine(nn_params, static))
            (policy_logits, _val, outputs), _ = apply_nn_with_outputs(
                net, nn_state, state_to_nn_input_fn(state)[None, ...]
            )
            return policy_logits.squeeze(0), expected_score(
                outputs["score"], score_bins
            ).squeeze()

        return score_eval_fn

    def eval_fn(state, params, *args):
        nn_params, nn_state = params
        # get the policy and value from the neural network
        nn = eqx.nn.inference_mode(eqx.combine(nn_params, static))
        (policy_logits, value), _ = apply_nn(
            nn, nn_state, state_to_nn_input_fn(state)[None, ...]
        )
        # return the raw policy logits, MCTS applies the (masked) softmax
        return policy_logits.squeeze(0), value.squeeze()

    return eval_fn


def make_nn_eval_fn_no_params_callable(
    nn: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    state_to_nn_input_fn: Callable[[Any], jax.Array],
) -> Callable[[Any, Any, jax.Array], tuple[jax.Array, jax.Array]]:
    """Creates a leaf evaluation function that uses a stateless neural net evaluation function (state) -> (policy, value).

    Args:
        nn: The stateless evaluation function.
        state_to_nn_input_fn: A function that converts the state to the input format expected by the neural network

    Returns:
        Callable: A function that evaluates the state using the neural network (state) -> (policy_logits, value)
    """

    def eval_fn(state, *args):
        # get the policy and value from the neural network
        policy_logits, value = nn(state_to_nn_input_fn(state)[None, ...])
        # return the raw policy logits, MCTS applies the (masked) softmax
        return policy_logits.squeeze(0), value.squeeze()

    return eval_fn
