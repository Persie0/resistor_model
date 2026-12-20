"""Decode band intervals and electrical alternatives, preserving ambiguity."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from math import exp, log

import numpy as np

from resistor_model.constants import BAND_COLORS
from resistor_model.decoder import _decode_one, decode_resistor
from resistor_model.decoding import _E24, STANDARD_MANTISSAS, mantissa3

# IEC E192 nominal series, rounded to three significant digits.
PRECISION = STANDARD_MANTISSAS | {round(100 * 10 ** (i / 192)) for i in range(192)}


@dataclass(frozen=True)
class Reading:
    ohms: float
    tolerance_percent: float | None
    tempco_ppm: float | None
    share: float  # Relative to retained valid paths, not calibrated confidence.


@dataclass(frozen=True)
class Scan:
    colors: tuple[str, ...]
    centers: tuple[int, ...]
    readings: tuple[Reading, ...]
    retained_mass: float  # Pre-prior valid mass under the enumerated layouts.
    sequence_support: float = 0.0  # Best layout weight times the selected color votes.

    @property
    def recommendation(self):
        """Conservative review policy for XL. Never auto-accept a resistance."""
        if self.sequence_support < 0.5 or not self.readings:
            return "retake"
        if self.ambiguous:
            return "check_direction"
        if self.readings[0].share <= 0.8 or self.retained_mass < 0.2:
            return "retake"
        nominal = decode_resistor(list(self.colors))
        if not nominal.valid:
            return "retake"
        top = self.readings[0]
        if (round(nominal.ohms, 8), nominal.tolerance_percent, nominal.tempco_ppm) != (
            top.ohms,
            top.tolerance_percent,
            top.tempco_ppm,
        ):
            return "retake"
        return "review_value"

    @property
    def strict_recommendation(self):
        """Require a larger share of legal evidence before suggesting a value."""
        decision = self.recommendation
        if decision == "review_value" and self.readings[0].share <= 0.9:
            return "retake"
        return decision

    @property
    def ambiguous(self):
        # Flag a reversible spatial code even if a soft prior favors one end.
        return (
            bool(self.colors)
            and "black" not in (self.colors[0], self.colors[-1])
            and decode_resistor(list(self.colors)).ambiguous
        )


def _softmax(x):
    p = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def _peaks(seg, heat):
    """One peak per visible stripe, with weak recovery from isolated color runs."""
    near = np.pad(heat, 1, constant_values=-1)
    maxima = (heat > near[:-2]) & (heat >= near[2:]) & (heat >= 0.15)
    ink = seg[:, 2:].max(axis=1)
    body = seg[:, :2].sum(axis=1)
    scores = {int(i): float(heat[i]) for i in np.flatnonzero(maxima & (ink > 0.10))}
    runs = np.flatnonzero(np.diff(np.r_[False, ink > body, False])).reshape(-1, 2)
    for left, right in runs:
        if right - left >= 3 and not any(left <= i < right for i in scores):
            mid = int((left + right - 1) // 2)
            if ink[mid] > 0.55:
                scores[mid] = 0.16
    keep = []
    for i in sorted(scores, key=scores.get, reverse=True):
        # A second maximum inside one uninterrupted stripe is not a second band.
        def separated(i, j):
            a, b = sorted((i, j))
            if b - a < 3:
                return False
            if seg[a, 2:].argmax() != seg[b, 2:].argmax():
                return True
            return body[a + 1 : b].max() >= 0.35

        if all(separated(i, j) for j in keep):
            keep.append(i)
        if len(keep) == 9:
            break
    return {i: scores[i] for i in sorted(keep)}


def _layouts(seg, heat, count):
    peaks = _peaks(seg, heat)
    votes, strength = {}, {}
    for i, confidence in peaks.items():
        window = seg[max(0, i - 2) : i + 3, 2:]
        p = window.sum(0)
        votes[i] = p / p.sum()
        # A weak center needs corroboration from the count head. Strong
        # separated centers are costly to omit, even on adjacent equal bands.
        strength[i] = 8 * (confidence - 0.3) + log(max(0.01, window.sum(1).mean()))
    paths = []
    for n in range(3, 7):
        for centers in combinations(peaks, n):
            score = log(max(float(count[n - 3]), 1e-12)) + sum(strength[i] for i in centers)
            paths.append((score, centers))
    if not paths:
        return [], peaks, votes
    paths.sort(reverse=True)
    layout_probs = _softmax(np.array([score for score, _ in paths]))
    return (
        [(layout_probs[i], centers) for i, (_, centers) in enumerate(paths[:6]) if layout_probs[i] >= 1e-6],
        peaks,
        votes,
    )


def decode_columns(seg, ctr, direction, count, *, series_bonus=0.0, direction_weight=0.0, allow_zero=False):
    """Single unbatched output, in seg/ctr/dir/cnt order, all raw logits.

    Direction evidence is opt-in until validated on real verified directions.
    A soft E-series bonus changes ranking only. It cannot remove a legal code.
    """
    seg = _softmax(np.asarray(seg, np.float64))
    heat = 1 / (1 + np.exp(-np.clip(np.asarray(ctr, np.float64), -50, 50)))
    side = _softmax(np.asarray(direction, np.float64) * direction_weight)
    count = _softmax(np.asarray(count, np.float64))
    layouts, peaks, votes = _layouts(seg, heat, count)
    if not layouts:
        if allow_zero and len(peaks) == 1:
            (i,) = peaks
            if peaks[i] >= 0.5 and votes[i][0] > 0.9:
                return Scan(("black",), (i,), (Reading(0.0, None, None, 1.0),), float(votes[i][0]))
        return Scan((), (), (), 0.0)
    best = layouts[0][1]
    spatial = tuple(BAND_COLORS[votes[i].argmax()] for i in best)
    support = float(layouts[0][0] * np.prod([votes[i].max() for i in best]))
    mass = 0.0
    totals = {}
    for layout_p, centers in layouts:
        choices = []
        for i in centers:
            p = votes[i]
            choices.append([(BAND_COLORS[j], log(p[j])) for j in np.argsort(-p)[:3] if p[j] >= 0.01])
        for combination in product(*choices):
            colors, logp = zip(*combination)
            for reverse in (0, 1):
                code = list(reversed(colors) if reverse else colors)
                if code[0] == "black":
                    continue
                reading = _decode_one(code)
                if not reading.valid or side[reverse] == 0:
                    continue
                score = log(layout_p) + log(side[reverse]) + sum(logp)
                mass += exp(score)
                if series_bonus:
                    m = mantissa3(reading)
                    preferred = m in PRECISION if len(code) > 4 else m / 10 in _E24
                    if preferred:
                        score += series_bonus
                # Normalize floating point roundoff (e.g. 3.3 vs 3.3000000000000003).
                key = (round(reading.ohms, 8), reading.tolerance_percent, reading.tempco_ppm)
                totals[key] = np.logaddexp(totals.get(key, -np.inf), score)
    if not totals:
        return Scan(spatial, best, (), 0.0, support)
    norm = np.logaddexp.reduce(list(totals.values()))
    ranked = sorted(totals, key=totals.get, reverse=True)
    top = tuple(Reading(*key, exp(totals[key] - norm)) for key in ranked[:3])
    return Scan(spatial, best, top, mass, support)
