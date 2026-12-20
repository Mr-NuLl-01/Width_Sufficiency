#!/usr/bin/env python3
"""Replay two scoped checks for the white-flow appendix (stdlib only)."""

import argparse
from fractions import Fraction as F
import itertools
import json
import math
from pathlib import Path


ALPHA = F(199, 200)
BETA = F(98, 99)
M = 10_000
K = 100
SIGMA = .02


def transition(a, b, refresh):
    return refresh * (a == b) + (1 - refresh) / 2


def covariance_fixture():
    # Uniform binary A, B; (A, B, AB) is a centered orthonormal input basis.
    states = tuple(itertools.product((-1, 1), repeat=2))
    phi = {x: (x[0], x[1], x[0] * x[1]) for x in states}
    c = [[F(0) for _ in range(3)] for _ in range(3)]
    for x, y, z in itertools.product(states, repeat=3):
        weight = F(1, 4)
        for future in (y, z):
            weight *= (transition(x[0], future[0], ALPHA)
                       * transition(x[1], future[1], BETA))
        raw = tuple(u + v for u, v in zip(phi[y], phi[z]))
        for i, j in itertools.product(range(3), repeat=2):
            c[i][j] += weight * F(raw[i] * raw[j], 2)
    expected = [1 + ALPHA**2, 1 + BETA**2, 1 + (ALPHA * BETA)**2]
    assert all(c[i][j] == (expected[i] if i == j else 0)
               for i, j in itertools.product(range(3), repeat=2))
    return [[str(entry) for entry in row] for row in c]


def fixture():
    # Exact checks on raw ramps; standardization gives unit vectors.
    a1 = tuple(1 if a < M // 4 or a >= 3 * M // 4 else -1 for a in range(M))
    a2 = tuple(2 * a - M + 1 for a in range(M))
    b = tuple(2 * j - K + 1 for j in range(K))
    assert sum(a1) == sum(a2) == sum(b) == sum(u * v for u, v in zip(a1, a2)) == 0
    assert set(a1) == {-1, 1}
    assert all(v > u for u, v in zip(a2, a2[1:]))
    assert all(v - u == 2 for u, v in zip(b, b[1:]))
    var_a2 = F(sum(v*v for v in a2), M)
    var_b = F(sum(v*v for v in b), K)
    assert var_a2 == F(M*M - 1, 3)
    assert var_b == F(K*K - 1, 3)
    exact_acc = BETA + (1 - BETA) / K
    assert exact_acc == F(99, 100)
    gap = ALPHA**2 - BETA**2
    assert gap > 0
    rows = []
    for t in (0, 100, 200, 400, 800):
        r = math.exp(-2 * float(gap) * t)
        h = r*r / (1+r*r)
        sep = 2 * math.sqrt(h / float(var_b))
        # At known A, the K equal-spaced scalar Gaussians have midpoint rules.
        oracle_gain = float(BETA) * (K-1)/K * math.erf(sep / (2*math.sqrt(2)*SIGMA))
        tv_gain = float(BETA) * math.sqrt(h) / (SIGMA * math.sqrt(2*math.pi))
        for d in (100, 512, 1000, 4096, 9999):
            rows.append({
                "sum_gradient_time": t,
                "width": d,
                "class_residual_energy_h": h,
                "per_coordinate_prediction_excess": float(gap) * h / d,
                "adjacent_class_spacing_in_first_coordinate": sep,
                "exact_next_class_accuracy_not_float_decoding": str(exact_acc),
                "noisy_next_class_accuracy_upper_gaussian_tv": min(float(exact_acc), 1/K + tv_gain),
                "noisy_next_class_accuracy_upper_A_revealed": 1/K + oracle_gain,
            })
    return {
        "scope": "closed-form witness and exact finite fixture, not an optimization run",
        "alpha": str(ALPHA), "beta": str(BETA), "M": M, "K": K,
        "positive_noise_per_coordinate": SIGMA,
        "spectral_gap_alpha_squared_minus_beta_squared": str(gap),
        "raw_background_ramp_variance": str(var_a2),
        "raw_class_ramp_variance": str(var_b),
        "exact_two_successor_covariance_binary_fixture_A_B_AB": covariance_fixture(),
        "witness_evaluations": rows,
    }


def compare(expected, actual):
    if isinstance(expected, float):
        assert isinstance(actual, (int, float)) and math.isclose(
            expected, actual, rel_tol=2e-13, abs_tol=1e-30), (expected, actual)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual)
        for e, a in zip(expected, actual):
            compare(e, a)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict) and expected.keys() == actual.keys()
        for k, v in expected.items():
            compare(v, actual[k])
    else:
        assert expected == actual, (expected, actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="compare with the shipped closed-form evaluations")
    args = parser.parse_args()
    result = fixture()
    if args.check:
        compare(json.loads(args.check.read_text()), result)
        print("PASS: exact two-successor rational covariance and all white-flow witness evaluations")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
