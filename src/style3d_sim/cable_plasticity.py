# SPDX-FileCopyrightText: Copyright (c) 2026 Zhejiang Linctex Digital Technology Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Material preparation and storage for the native cable plasticity model."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import numpy as np
from numpy.typing import ArrayLike
import warp as wp


def _parameter(name: str, value: ArrayLike, count: int) -> np.ndarray:
    if isinstance(value, wp.array):
        value = value.numpy()
    values = np.asarray(value, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(count, values.item())
    if values.shape != (count,):
        raise ValueError(f"{name} must be a scalar or one value per cable joint ({count}).")
    # Overflow must not silently turn a finite yield threshold into a disabled channel.
    if np.any(np.isfinite(values) & (np.abs(values) > np.finfo(np.float32).max)):
        raise ValueError(f"{name} exceeds the float32 range.")
    return values.astype(np.float32)


def _dual_lengths(model: newton.Model, joints: np.ndarray) -> np.ndarray:
    """Match Newton's section-rigidity discretization for rods with one capsule per segment."""
    half_lengths = np.full(model.body_count, np.nan, dtype=np.float32)
    if model.shape_count:
        bodies = model.shape_body.numpy()
        capsules = (bodies >= 0) & (model.shape_type.numpy() == int(newton.GeoType.CAPSULE))
        owners = bodies[capsules]
        half_lengths[owners] = model.shape_scale.numpy()[capsules, 1]
        # A compound body has no unambiguous rod length.
        half_lengths[np.bincount(owners, minlength=model.body_count) > 1] = np.nan
    parents = model.joint_parent.numpy()[joints]
    children = model.joint_child.numpy()[joints]
    lengths = np.full(len(joints), np.nan, dtype=np.float32)
    paired = (parents >= 0) & (children >= 0)
    lengths[paired] = half_lengths[parents[paired]] + half_lengths[children[paired]]
    return lengths


@dataclass
class CablePlasticity:
    """Keep all six non-owning native views alive across steps and solver reinitialization."""

    lengths: wp.array
    thresholds: wp.array
    hardening: wp.array
    strain: wp.array
    accumulated: wp.array
    elastic_twist: wp.array

    @classmethod
    def create(
        cls,
        model: newton.Model,
        joints: wp.array,
        *,
        bend_yield: ArrayLike,
        twist_yield: ArrayLike,
        bend_hardening: ArrayLike,
        twist_hardening: ArrayLike,
        bend_length: ArrayLike | None,
        twist_length: ArrayLike | None,
    ) -> CablePlasticity | None:
        count = len(joints)
        thresholds = np.empty((count, 2), dtype=np.float32)
        hardening = np.empty_like(thresholds)
        lengths = np.ones_like(thresholds)
        inferred = None
        for axis, (name, limit, ratio, length) in enumerate((
            ("bend", bend_yield, bend_hardening, bend_length),
            ("twist", twist_yield, twist_hardening, twist_length),
        )):
            thresholds[:, axis] = _parameter(f"{name}_yield", limit, count)
            hardening[:, axis] = _parameter(f"{name}_hardening", ratio, count)
            if not np.all(thresholds[:, axis] > 0.0):
                raise ValueError(f"{name}_yield must be positive or +infinity.")
            if not np.all(np.isfinite(hardening[:, axis]) & (hardening[:, axis] >= 0.0)):
                raise ValueError(f"{name}_hardening must be finite and nonnegative.")
            active = np.isfinite(thresholds[:, axis])
            if length is not None:
                lengths[:, axis] = _parameter(f"{name}_length", length, count)
            elif active.any():
                if inferred is None:
                    inferred = _dual_lengths(model, joints.numpy())
                # Native validation needs positive lengths even for inactive rows, which never use them.
                lengths[active, axis] = inferred[active]
            if not np.all(np.isfinite(lengths[:, axis]) & (lengths[:, axis] > 0.0)):
                raise ValueError(f"Provide a finite positive {name}_length for each cable joint in metres.")

        if not np.isfinite(thresholds).any():
            return None
        device = model.device
        return cls(
            lengths=wp.array(lengths, dtype=wp.vec2, device=device),
            thresholds=wp.array(thresholds, dtype=wp.vec2, device=device),
            hardening=wp.array(hardening, dtype=wp.vec2, device=device),
            strain=wp.zeros(count, dtype=wp.vec3, device=device),
            accumulated=wp.zeros(count, dtype=wp.vec2, device=device),
            elastic_twist=wp.zeros(count, dtype=wp.float32, device=device),
        )
