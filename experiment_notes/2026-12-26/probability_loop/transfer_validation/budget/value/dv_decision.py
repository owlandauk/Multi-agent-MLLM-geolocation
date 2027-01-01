"""Hybrid candidate. No fitting and no ground-truth inputs."""
import numpy as np
from correction import prepare,payoff,forecast


def correction_values(D,a,city,specific,street):
    z=prepare(D,a,city,specific,street)
    rewards=payoff(D,z['s'],z['w'],25)
    full=np.ones(len(a))
    def pair(alpha=None,belief=None):
        return forecast(z,rewards,alpha=alpha,coverage=full,belief=belief)
    # Sensitivity to shared errors and hierarchy feedback. Each entry is
    # expected corrected and damaged thresholds, on a five-threshold scale.
    return dict(mixed=pair(),clean=pair(alpha=np.ones_like(z['alpha'])),
                before=pair(belief=z['pre']),
                discounted=forecast(z,rewards,alpha=.5*z['alpha']))


def net(pair):
    return (pair[:,0]-pair[:,1])/5


def priority(D,a,city,specific,street,frozen_score):
    return frozen_score+net(correction_values(D,a,city,specific,street)['mixed'])
