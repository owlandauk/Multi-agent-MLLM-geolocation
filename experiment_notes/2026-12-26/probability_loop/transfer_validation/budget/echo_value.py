"""One remaining query. Compare a location-dependent channel with a repeated vote."""
import numpy as np


def norm(p):
    return p / np.maximum(p.sum(-1, keepdims=True), 1e-12)


def value(D, paired=False):
    """Inputs are six proposals and two optional, already paid auxiliary points.
    Missing and unavailable sites have distance 1e6, including on the diagonal.
    A repeated draw follows the proposal distribution independently of truth.
    """
    assert D.shape[1:] == (8, 8)
    valid = np.diagonal(D, axis1=1, axis2=2) < 1e5
    p = valid.astype(float)
    # Share one unit of mass between auxiliary observations.
    p[:, 6:] *= .5
    prior = norm(p)
    repeat = p.copy()
    if paired:
        repeat[:, 3:6] = 0  # 32B shares the 7B family
    repeat = norm(repeat)
    repeat = np.where(repeat.sum(1, keepdims=True) > 0, repeat, prior)
    # Avoid counting nearby duplicate sites as additional observation outcomes.
    density = (D <= 200).sum(2)
    sites = valid / np.maximum(density, 1)
    kernel = sum(1 / (1 + (D/r)**2) for r in (200, 750)) / 2
    signal = norm(kernel * sites[:, None, :])
    echo = norm((repeat[:, None, :] * kernel).sum(1) * sites)
    # Joint P(truth, observed site) under informative and conditionally null X.
    result = {}
    local = sum((D <= r).astype(float) for r in (1, 25, 200, 750, 2500))/5
    broad = (D <= 2500).astype(float)
    for name, alpha in [('signal', 1.), ('mixture', .5), ('null', 0.)]:
        joint = prior[:, :, None]*(alpha*signal + (1-alpha)*echo[:, None, :])
        assert np.allclose(joint.sum(2), prior)
        for tag, U in [('', local), ('_coarse', broad)]:
            # One action serves all radii. Marginalize before taking the difference.
            pay = U @ joint
            evsi = pay.max(1).sum(1) - pay.sum(2).max(1)
            assert evsi.min() > -1e-9
            result[name+tag] = np.maximum(0, evsi)
    assert np.max(result['null']) < 1e-9
    return result
