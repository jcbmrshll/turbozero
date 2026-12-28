"""Cheap all-to-all attention mixers for Othello ConvNeXt blocks (`AZResnetConfig.mixer`).

`SlotAttention` routes the 64 board squares through a small set of `M` learned latent slots
(default `M = 16`, `H = 4` heads, `qk_dim = 8`, `v_dim = 8`), performing:
  1. Gather (`64 -> M`): slots attend over all board squares (QK-norm softmax),
  2. Slot mix (`M -> M`): lightweight all-to-all self-attention between the `M` slots,
  3. Broadcast (`M -> 64`): each board square attends back over the updated slots,
paired with a generic 3x3 depthwise local residual (`Depthwise`).

Because the slot path uses no coordinate tables, it is strictly D4-equivariant by construction
and avoids the `(H, 64, 64)` score matrices and gather tables of full 64x64 attention.
"""

from __future__ import annotations

import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp

from core.networks.azresnet import (
    Depthwise,
    Mixer,
    Norm,
    NormMaker,
    Stats,
    conv,
    conv_norm,
    conv_norms,
    convolve,
    square_taps,
    zero_scale,
)

MAX_LOG_SCALE = math.log(50.0)


def _l2_norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    x32 = x.astype(jnp.float32)
    return x32 * jax.lax.rsqrt(jnp.sum(jnp.square(x32), axis=-1, keepdims=True) + eps)


class SlotAttention(eqx.Module):
    """Bottleneck latent-slot attention (`64 <-> M`) + generic 3x3 depthwise local residual."""

    local_dw: Depthwise
    q_conv: eqx.nn.Conv2d
    q_norm: Norm
    k_conv: eqx.nn.Conv2d
    k_norm: Norm
    v_conv: eqx.nn.Conv2d
    v_norm: Norm
    slot_q: jax.Array
    slot_mix_qkv: eqx.nn.Linear
    slot_write_kv: eqx.nn.Linear
    out_proj: eqx.nn.Conv2d
    log_scale_read: jax.Array
    log_scale_mix: jax.Array
    log_scale_write: jax.Array
    num_slots: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    qk_dim: int = eqx.field(static=True)
    v_dim: int = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        *,
        num_slots: int = 16,
        num_heads: int = 4,
        qk_dim: int = 8,
        v_dim: int = 8,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        if num_slots <= 0 or num_heads <= 0 or qk_dim <= 0 or v_dim <= 0:
            raise ValueError(
                f"SlotAttention dims must be positive, got slots={num_slots}, "
                f"heads={num_heads}, qk_dim={qk_dim}, v_dim={v_dim}"
            )
        qk_total = num_heads * qk_dim
        v_total = num_heads * v_dim
        keys = jax.random.split(key, 8)
        self.local_dw = Depthwise(channels, square_taps(3), key=keys[0])
        self.q_conv = conv(channels, qk_total, 1, keys[1])
        self.q_norm = make_norm(qk_total, stats, 1)
        self.k_conv = conv(channels, qk_total, 1, keys[2])
        self.k_norm = make_norm(qk_total, stats, 1)
        self.v_conv = conv(channels, v_total, 1, keys[3])
        self.v_norm = make_norm(v_total, stats, 1)
        self.slot_q = jax.random.normal(keys[4], (num_heads, num_slots, qk_dim))
        self.slot_mix_qkv = eqx.nn.Linear(
            v_total, 2 * qk_total + v_total, use_bias=False, key=keys[5]
        )
        self.slot_write_kv = eqx.nn.Linear(
            v_total, qk_total + v_total, use_bias=False, key=keys[6]
        )
        self.out_proj = conv(v_total, channels, 1, keys[7])
        init_log_scale = math.log(math.sqrt(qk_dim))
        self.log_scale_read = jnp.full((num_heads,), init_log_scale, dtype=jnp.float32)
        self.log_scale_mix = jnp.full((num_heads,), init_log_scale, dtype=jnp.float32)
        self.log_scale_write = jnp.full((num_heads,), init_log_scale, dtype=jnp.float32)
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.qk_dim = qk_dim
        self.v_dim = v_dim

    @property
    def kernel_size(self) -> int:
        # Full-board receptive field (matching GatedScan and PatternMixer)
        return 15

    def no_decay_weights(self) -> list[jax.Array]:
        # L2-normalized slot query directions should not be shrunk by AdamW weight decay.
        return [self.slot_q]

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        _, height, width = x.shape
        squares = height * width
        h = self.num_heads
        m = self.num_slots
        d = self.qk_dim
        dv = self.v_dim
        qk_total = h * d
        v_total = h * dv

        y_local = self.local_dw(x, dtype)

        (q_map, k_map, v_map), state = conv_norms(
            [self.q_conv, self.k_conv, self.v_conv],
            [self.q_norm, self.k_norm, self.v_norm],
            x,
            state,
            dtype,
        )
        # Reshape board projections to (H, squares, dim)
        q_b = _l2_norm(jnp.moveaxis(q_map.reshape(h, d, squares), -1, -2))
        k_b = _l2_norm(jnp.moveaxis(k_map.reshape(h, d, squares), -1, -2))
        v_b = jnp.moveaxis(v_map.reshape(h, dv, squares), -1, -2).astype(jnp.float32)

        # 1. Gather (squares -> M slots)
        slot_q = _l2_norm(self.slot_q)
        scale_r = jnp.exp(jnp.minimum(self.log_scale_read, MAX_LOG_SCALE))
        logits_r = scale_r[:, None, None] * jnp.einsum("hmd,hqd->hmq", slot_q, k_b)
        attn_r = jax.nn.softmax(logits_r, axis=-1)
        slots = jnp.einsum("hmq,hqv->hmv", attn_r, v_b)  # (H, M, dv)
        # Flatten heads into (M, v_total) for slot-to-slot interaction
        slots_flat = jnp.moveaxis(slots, 0, 1).reshape(m, v_total)

        # 2. Slot-to-slot self-attention mix (M -> M) with residual
        mix_proj = jax.vmap(self.slot_mix_qkv)(slots_flat)  # (M, 2*qk_total + v_total)
        sq = _l2_norm(jnp.moveaxis(mix_proj[:, :qk_total].reshape(m, h, d), 0, 1))
        sk = _l2_norm(
            jnp.moveaxis(mix_proj[:, qk_total : 2 * qk_total].reshape(m, h, d), 0, 1)
        )
        sv = jnp.moveaxis(mix_proj[:, 2 * qk_total :].reshape(m, h, dv), 0, 1)
        scale_m = jnp.exp(jnp.minimum(self.log_scale_mix, MAX_LOG_SCALE))
        logits_m = scale_m[:, None, None] * jnp.einsum("hmd,hnd->hmn", sq, sk)
        attn_m = jax.nn.softmax(logits_m, axis=-1)
        slots_delta = jnp.moveaxis(
            jnp.einsum("hmn,hnv->hmv", attn_m, sv), 0, 1
        ).reshape(m, v_total)
        slots_flat = slots_flat + slots_delta

        # 3. Broadcast (M slots -> squares)
        write_proj = jax.vmap(self.slot_write_kv)(slots_flat)  # (M, qk_total + v_total)
        kw = _l2_norm(jnp.moveaxis(write_proj[:, :qk_total].reshape(m, h, d), 0, 1))
        vw = jnp.moveaxis(write_proj[:, qk_total:].reshape(m, h, dv), 0, 1)
        scale_w = jnp.exp(jnp.minimum(self.log_scale_write, MAX_LOG_SCALE))
        logits_w = scale_w[:, None, None] * jnp.einsum("hpd,hmd->hpm", q_b, kw)
        attn_w = jax.nn.softmax(logits_w, axis=-1)
        y_heads = jnp.einsum("hpm,hmv->hpv", attn_w, vw)  # (H, squares, dv)
        y_grid = jnp.moveaxis(y_heads, 1, 2).reshape(v_total, height, width)

        y_attn = convolve(self.out_proj, y_grid, dtype)
        return y_local.astype(jnp.float32) + y_attn.astype(jnp.float32), state


def slot_attention_mixer(
    *,
    num_slots: int = 16,
    num_heads: int = 4,
    qk_dim: int = 8,
    v_dim: int = 8,
) -> functools.partial:
    """Factory for `AZResnetConfig.mixer` making `SlotAttention` blocks."""
    return functools.partial(
        SlotAttention,
        num_slots=num_slots,
        num_heads=num_heads,
        qk_dim=qk_dim,
        v_dim=v_dim,
    )


class MicroSlotAttention(eqx.Module):
    """Lightweight parallel slot-attention side-branch operating on the last `slice_dim`
    channels of the trunk (default 16), sharing Q = K and routing through `M = 8` latent slots.

    Ends in a zero-initialized BatchNorm scale (`zero_scale`) so a `ScanPlusMicroSlot` block
    starts bit-for-bit identical to plain `GatedScan`.
    """

    qk_conv: eqx.nn.Conv2d
    qk_norm: Norm
    v_conv: eqx.nn.Conv2d
    v_norm: Norm
    slot_q: jax.Array
    slot_mix_qkv: eqx.nn.Linear
    slot_write_kv: eqx.nn.Linear
    out_proj: eqx.nn.Conv2d
    out_norm: Norm
    log_scale_read: jax.Array
    log_scale_mix: jax.Array
    log_scale_write: jax.Array
    slice_dim: int = eqx.field(static=True)
    num_slots: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    qk_dim: int = eqx.field(static=True)
    v_dim: int = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        *,
        slice_dim: int = 16,
        num_slots: int = 8,
        num_heads: int = 2,
        qk_dim: int = 8,
        v_dim: int = 8,
        key: jax.Array,
        make_norm: NormMaker,
        stats: Stats,
    ):
        if not (0 < slice_dim <= channels):
            raise ValueError(
                f"MicroSlotAttention slice_dim must be in 1..{channels}, got {slice_dim}"
            )
        if num_slots <= 0 or num_heads <= 0 or qk_dim <= 0 or v_dim <= 0:
            raise ValueError(
                f"MicroSlotAttention dims must be positive, got slots={num_slots}, "
                f"heads={num_heads}, qk_dim={qk_dim}, v_dim={v_dim}"
            )
        qk_total = num_heads * qk_dim
        v_total = num_heads * v_dim
        keys = jax.random.split(key, 6)
        self.qk_conv = conv(slice_dim, qk_total, 1, keys[0])
        self.qk_norm = make_norm(qk_total, stats, 1)
        self.v_conv = conv(slice_dim, v_total, 1, keys[1])
        self.v_norm = make_norm(v_total, stats, 1)
        self.slot_q = jax.random.normal(keys[2], (num_heads, num_slots, qk_dim))
        self.slot_mix_qkv = eqx.nn.Linear(
            v_total, 2 * qk_total + v_total, use_bias=False, key=keys[3]
        )
        self.slot_write_kv = eqx.nn.Linear(
            v_total, qk_total + v_total, use_bias=False, key=keys[4]
        )
        self.out_proj = conv(v_total, slice_dim, 1, keys[5])
        self.out_norm = zero_scale(make_norm(slice_dim, stats, 1))
        init_log_scale = math.log(math.sqrt(qk_dim))
        self.log_scale_read = jnp.full((num_heads,), init_log_scale, dtype=jnp.float32)
        self.log_scale_mix = jnp.full((num_heads,), init_log_scale, dtype=jnp.float32)
        self.log_scale_write = jnp.full((num_heads,), init_log_scale, dtype=jnp.float32)
        self.slice_dim = slice_dim
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.qk_dim = qk_dim
        self.v_dim = v_dim

    def no_decay_weights(self) -> list[jax.Array]:
        return [self.slot_q]

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        _, height, width = x.shape
        squares = height * width
        h = self.num_heads
        m = self.num_slots
        d = self.qk_dim
        dv = self.v_dim
        qk_total = h * d
        v_total = h * dv

        x_slice = x[-self.slice_dim :]
        (qk_map, v_map), state = conv_norms(
            [self.qk_conv, self.v_conv],
            [self.qk_norm, self.v_norm],
            x_slice,
            state,
            dtype,
        )
        # Share Q = K on the board squares to cut projection MACs
        qk_b = _l2_norm(jnp.moveaxis(qk_map.reshape(h, d, squares), -1, -2))
        v_b = jnp.moveaxis(v_map.reshape(h, dv, squares), -1, -2).astype(jnp.float32)

        # 1. Gather (squares -> M slots)
        slot_q = _l2_norm(self.slot_q)
        scale_r = jnp.exp(jnp.minimum(self.log_scale_read, MAX_LOG_SCALE))
        logits_r = scale_r[:, None, None] * jnp.einsum("hmd,hqd->hmq", slot_q, qk_b)
        slots = jnp.einsum("hmq,hqv->hmv", jax.nn.softmax(logits_r, axis=-1), v_b)
        slots_flat = jnp.moveaxis(slots, 0, 1).reshape(m, v_total)

        # 2. Slot-to-slot mix (M -> M) with residual
        mix_proj = jax.vmap(self.slot_mix_qkv)(slots_flat)
        sq = _l2_norm(jnp.moveaxis(mix_proj[:, :qk_total].reshape(m, h, d), 0, 1))
        sk = _l2_norm(
            jnp.moveaxis(mix_proj[:, qk_total : 2 * qk_total].reshape(m, h, d), 0, 1)
        )
        sv = jnp.moveaxis(mix_proj[:, 2 * qk_total :].reshape(m, h, dv), 0, 1)
        scale_m = jnp.exp(jnp.minimum(self.log_scale_mix, MAX_LOG_SCALE))
        logits_m = scale_m[:, None, None] * jnp.einsum("hmd,hnd->hmn", sq, sk)
        slots_delta = jnp.moveaxis(
            jnp.einsum("hmn,hnv->hmv", jax.nn.softmax(logits_m, axis=-1), sv), 0, 1
        ).reshape(m, v_total)
        slots_flat = slots_flat + slots_delta

        # 3. Broadcast (M slots -> squares)
        write_proj = jax.vmap(self.slot_write_kv)(slots_flat)
        kw = _l2_norm(jnp.moveaxis(write_proj[:, :qk_total].reshape(m, h, d), 0, 1))
        vw = jnp.moveaxis(write_proj[:, qk_total:].reshape(m, h, dv), 0, 1)
        scale_w = jnp.exp(jnp.minimum(self.log_scale_write, MAX_LOG_SCALE))
        logits_w = scale_w[:, None, None] * jnp.einsum("hpd,hmd->hpm", qk_b, kw)
        y_heads = jnp.einsum("hpm,hmv->hpv", jax.nn.softmax(logits_w, axis=-1), vw)
        y_grid = jnp.moveaxis(y_heads, 1, 2).reshape(v_total, height, width)

        return conv_norm(self.out_proj, self.out_norm, y_grid, state, dtype)


class ParallelMixer(eqx.Module):
    """Runs a primary mixer (e.g. `GatedScan`) in parallel with a `MicroSlotAttention`
    side-branch that adds its zero-initialized output onto the last `slice_dim` channels."""

    primary: Mixer
    side: MicroSlotAttention

    @property
    def kernel_size(self) -> int:
        return self.primary.kernel_size

    def no_decay_weights(self) -> list[jax.Array]:
        out = []
        fn = getattr(self.primary, "no_decay_weights", None)
        if fn is not None:
            out.extend(fn())
        out.extend(self.side.no_decay_weights())
        return out

    def __call__(
        self, x: jax.Array, state: eqx.nn.State, dtype: jnp.dtype
    ) -> tuple[jax.Array, eqx.nn.State]:
        y, state = self.primary(x, state, dtype)
        delta, state = self.side(x, state, dtype)
        s = self.side.slice_dim
        y = y.at[-s:].add(delta.astype(y.dtype))
        return y, state


def parallel_micro_slot_mixer(
    primary_maker: functools.partial,
    *,
    slice_dim: int = 16,
    num_slots: int = 8,
    num_heads: int = 2,
    qk_dim: int = 8,
    v_dim: int = 8,
) -> functools.partial:
    """Factory for `AZResnetConfig.mixer` pairing `primary_maker` with `MicroSlotAttention`."""

    def make(
        channels: int, *, key: jax.Array, make_norm: NormMaker, stats: Stats
    ) -> ParallelMixer:
        k1, k2 = jax.random.split(key, 2)
        return ParallelMixer(
            primary=primary_maker(channels, key=k1, make_norm=make_norm, stats=stats),
            side=MicroSlotAttention(
                channels,
                slice_dim=slice_dim,
                num_slots=num_slots,
                num_heads=num_heads,
                qk_dim=qk_dim,
                v_dim=v_dim,
                key=k2,
                make_norm=make_norm,
                stats=stats,
            ),
        )

    return functools.partial(make)
