"""Small exact two-query reference solver, separate from the deployed stop rule.

A model supplies a predictive joint law p(latent state, N symbol, V symbol | initial
observations). It never supplies the target image's realized N or V before purchase.
The latent state can be a pair (possible position, shared failure mode). Utility
columns are possible states, not evaluation labels. Costs use units of utility.
"""
from functools import lru_cache

import numpy as np


def scale_utility(distances_km, weights=None):
    """Distances between candidate actions and hypothetical locations, not labels."""
    radii = np.array([1., 25., 200., 750., 2500.])
    w = np.ones(5) if weights is None else np.asarray(weights, float)
    if w.shape != (5,) or not np.isfinite(w).all() or w.min() < 0 or w.sum() <= 0:
        raise ValueError('invalid scale weights')
    d = np.asarray(distances_km, float)
    if d.ndim != 2 or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError('invalid action-state distance table')
    return (d[..., None] <= radii) @ (w / w.sum())


def plan(joint, utility, available, costs, *, n=None, v=None, horizon=2):
    """Return scores and current action. Call again after observing a paid symbol.

    available(n, v) lists candidate indices allowed by this observation history.
    A candidate outside the initial set can be activated by its observed symbol.
    Positions and likelihoods used for lookahead must be hypothetical. A missing
    cost disables that query. Prices may include a nonnegative budget multiplier.
    """
    law = np.asarray(joint, float)
    u = np.asarray(utility, float)
    if law.ndim != 3 or not np.isfinite(law).all() or law.min() < 0 or not np.isclose(law.sum(), 1):
        raise ValueError('expected a joint probability law over state, N, V')
    if u.ndim != 2 or u.shape[1] != len(law) or not np.isfinite(u).all():
        raise ValueError('expected utility[action, state]')
    if horizon not in (0, 1, 2) or any(
        k not in ('N','V') or not np.isfinite(c) or c < 0 for k,c in costs.items()
    ):
        raise ValueError('invalid horizon or query costs')
    for symbol, count in zip((n,v), law.shape[1:]):
        if symbol is not None and not (0 <= symbol < count):
            raise ValueError('invalid observed symbol')

    @lru_cache(None)
    def solve(n, v, left):
        table = law
        if n is not None:
            table = table[:, n:n+1, :]
        if v is not None:
            table = table[:, :, v:v+1]
        mass = table.sum()
        if mass <= 0:
            raise ValueError('observation has zero predictive mass')
        belief = table.sum(axis=(1, 2)) / mass
        choices = list(available(n, v))
        if not choices or any(i < 0 or i >= len(u) for i in choices):
            raise ValueError('invalid terminal candidates')
        terminal = u[choices] @ belief
        winner = int(terminal.argmax())
        scores = {'STOP':float(terminal[winner])}
        if left:
            for action, old, axes in [('N',n,(0,2)), ('V',v,(0,1))]:
                if old is not None or action not in costs:
                    continue
                probabilities = table.sum(axis=axes) / mass
                value = -costs[action]
                for z, probability in enumerate(probabilities):
                    if probability == 0:
                        continue
                    child = solve(z,v,left-1) if action == 'N' else solve(n,z,left-1)
                    value += probability * child['value']
                scores[action] = float(value)
        best = max(scores, key=scores.get)
        if scores[best] <= scores['STOP'] + 1.e-12:
            best = 'STOP'
        return dict(action=best, value=scores[best], scores=scores,
                    stop_candidate=choices[winner], belief=belief)

    return solve(n, v, horizon)
