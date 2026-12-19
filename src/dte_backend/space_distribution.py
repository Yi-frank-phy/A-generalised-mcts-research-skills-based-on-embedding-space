"""Entropy-matched radial distribution for the new controller."""

from __future__ import annotations
import math
import numpy as np
from .space_measure import intrinsic_cell_volumes, volume_reward_statistics


def _vec(values: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(values, dtype=float)
    if out.ndim != 1 or len(out) == 0 or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite non-empty 1D array")
    return out


def _phase_space(radii: np.ndarray, volumes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = _vec(radii, "radii")
    v = _vec(volumes, "cell_volumes")
    if len(r) != len(v) or np.any(r < 0.0) or np.any(v <= 0.0):
        raise ValueError("radii/volumes must align, with radii >=0 and volumes >0")
    return r, v


def boltzmann_distribution(radii: np.ndarray, temperature: float, volumes: np.ndarray) -> np.ndarray:
    r, v = _phase_space(radii, volumes)
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError("temperature must be finite and positive")
    logw = np.log(v) - r / temp
    logw -= np.max(logw)
    weights = np.exp(logw)
    return weights / np.sum(weights)


def entropy_of_density(probabilities: np.ndarray, volumes: np.ndarray) -> float:
    p = _vec(probabilities, "probabilities")
    v = _vec(volumes, "cell_volumes")
    if len(p) != len(v) or np.any(p < 0.0) or np.any(v <= 0.0) or np.sum(p) <= 0.0:
        raise ValueError("invalid probability/volume arrays")
    p = p / np.sum(p)
    mask = p > 0.0
    return float(-np.sum(p[mask] * np.log(p[mask] / v[mask])))


def _solve_boltzmann_for_entropy(
    radii: np.ndarray,
    volumes: np.ndarray,
    target_entropy: float,
) -> tuple[float, np.ndarray]:
    r, v = _phase_space(radii, volumes)
    target = float(target_entropy)
    if not np.isfinite(target) or np.allclose(r, r[0]):
        raise ValueError("target entropy and radii must define a nontrivial phase space")

    log_v = np.log(v)
    r_shift = r - float(r.min())
    max_entropy = math.log(float(v.sum()))

    def eval_state(temp: float) -> tuple[float, float, np.ndarray]:
        inv_t = 1.0 / temp
        logw = log_v - r_shift * inv_t
        max_logw = float(logw.max())
        weights = np.exp(logw - max_logw)
        total = float(weights.sum())
        probs = weights / total
        mean_r = float(np.dot(probs, r_shift))
        # -sum p log(p/v) = max_logw + log(sum exp(logw - max_logw)) + E_p[r_shift] / T
        h_val = max_logw + math.log(total) + mean_r * inv_t
        diff = r_shift - mean_r
        var_r = float(np.dot(probs, diff * diff))
        dh_val = var_r * inv_t * inv_t * inv_t
        return h_val, dh_val, probs

    tolerance = 1e-10
    solve_tol = 1e-12
    low = 1e-8
    cold, _, cold_probs = eval_state(low)
    if target < cold - tolerance:
        raise ValueError("target_entropy is below the cold-limit entropy")
    if abs(target - cold) <= tolerance:
        return low, cold_probs
    if target > max_entropy + tolerance:
        raise ValueError("target_entropy exceeds the local phase-space maximum")

    high = 1.0
    high_h, _, high_probs = eval_state(high)
    while high_h < target - tolerance and high < 1e16:
        high *= 2.0
        high_h, _, high_probs = eval_state(high)
    if high_h < target - tolerance:
        raise ValueError("could not bracket target_entropy")
    if abs(high_h - target) <= solve_tol:
        return float(high), high_probs

    t = math.sqrt(low * high) if high > 10.0 * low else 0.5 * (low + high)
    prev_width = high - low
    stalled_newton = 0
    for _ in range(128):
        cur, dh, probs = eval_state(t)
        err = cur - target
        if abs(err) <= solve_tol:
            return float(t), probs
        if cur < target:
            low = t
        else:
            high = t
        width = high - low
        if width <= 1e-15 * max(1.0, t):
            return float(t), probs
        if dh > 0.0 and math.isfinite(dh):
            cand = t - err / dh
            if low < cand < high:
                if width > 0.5 * prev_width:
                    stalled_newton += 1
                else:
                    stalled_newton = 0
                if stalled_newton < 2:
                    prev_width = width
                    t = cand
                    continue
        stalled_newton = 0
        prev_width = width
        t = 0.5 * (low + high)

    mid = 0.5 * (low + high)
    return float(mid), eval_state(mid)[2]


def temperature_for_entropy(radii: np.ndarray, volumes: np.ndarray, target_entropy: float) -> float:
    return _solve_boltzmann_for_entropy(radii, volumes, target_entropy)[0]


def _node_reward_sd_from_volumes(
    radii: np.ndarray,
    volumes: np.ndarray,
    occupancy_fraction: float,
    *,
    reward_values: np.ndarray | None = None,
) -> dict[str, float]:
    rho = float(occupancy_fraction)
    if not np.isfinite(rho) or not 0.0 < rho <= 1.0:
        raise ValueError("occupancy_fraction must lie in (0,1]")
    target = float(-math.log(rho))
    temperature, probabilities = _solve_boltzmann_for_entropy(radii, volumes, target)

    if reward_values is None:
        stats = volume_reward_statistics(radii, volumes, probabilities)
        reward_mean = float(stats["mean"])
        reward_sd = float(stats["sd"])
    else:
        reward = _vec(reward_values, "reward_values")
        if len(reward) != len(radii) or np.any(reward < 0.0):
            raise ValueError("reward_values must be non-negative and align with radii")
        reward_mean = float(np.dot(probabilities, reward))
        diff = reward - reward_mean
        reward_sd = math.sqrt(float(np.dot(probabilities, diff * diff)))

    return {
        "temperature": temperature,
        "target_entropy": target,
        "volume_reward_mean": reward_mean,
        "volume_reward_sd": reward_sd,
        "geometric_half_peak_sd": min(float(temperature * math.log(2.0)), float(np.max(radii))),
    }


def node_reward_sd_from_occupancy(
    radii: np.ndarray,
    reference_density: np.ndarray,
    occupancy_fraction: float,
    *,
    reward_values: np.ndarray | None = None,
) -> dict[str, float]:
    rho = float(occupancy_fraction)
    if not np.isfinite(rho) or not 0.0 < rho <= 1.0:
        raise ValueError("occupancy_fraction must lie in (0,1]")
    volumes = intrinsic_cell_volumes(reference_density)
    return _node_reward_sd_from_volumes(
        radii,
        volumes,
        rho,
        reward_values=reward_values,
    )
