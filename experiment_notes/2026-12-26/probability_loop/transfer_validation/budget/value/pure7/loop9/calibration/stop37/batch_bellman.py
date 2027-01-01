"""Exact vectorized two-step backup for V37's four fixed terminal actions."""
from types import SimpleNamespace as NS
import numpy as np
from belief_planner import plan

def backup(law,cost):
    # law[i,n,v] = predictive mass and four *unnormalized* expected utilities.
    # At mask m the permitted stop action is V37 on exactly those purchases.
    joint=law[:,:,:,0]
    np.testing.assert_allclose(joint.sum((1,2)),1)
    assert np.all(joint>=0) and np.all(law[:,:,:,1:]<=joint[...,None]+1.e-10)
    moment=law[:,:,:,1:]
    root=moment.sum((1,2))
    stop=root[:,0]
    one=root[:,1:3]-stop[:,None]-cost
    two=one.copy()
    continuation={}
    for a,axis in [(1,2),(2,1)]:
        prob=joint.sum(axis)
        branch=moment.sum(axis)
        delta=branch[:,:,3]-branch[:,:,a]-cost[2-a]*prob
        two[:,a-1]+=np.maximum(delta,0.).sum(1)
        continuation[a]=np.divide(delta,prob,out=np.zeros_like(delta),where=prob>0)
    return NS(stop=stop,one=one,two=two,later=continuation)

def reference_plan(table,cost,n=None,v=None,horizon=2):
    # Each latent scenario (N,V) carries the conditional mean of the joint
    # spatial payoff. Equivalent to keeping all its location particles.
    p=table[:,:,0].ravel()
    law=np.diag(p).reshape(len(p),*table.shape[:2])
    u=table[:,:,1:].reshape(-1,4).T/p.clip(1e-30)
    def allowed(n,v):
        return [int(n is not None)+2*int(v is not None)]
    return plan(law,u,allowed,dict(zip(('N','V'),cost)),n=n,v=v,horizon=horizon)

def check(law,cost):
    out=backup(law,cost)
    for i,table in enumerate(law):
        for horizon,values in [(1,out.one),(2,out.two)]:
            answer=reference_plan(table,cost,horizon=horizon)['scores']
            np.testing.assert_allclose([answer[k]-answer['STOP'] for k in ('N','V')],values[i],atol=1.e-11)
        for action,k in [(1,'V'),(2,'N')]:
            z=table[:,:,0].sum(2-action).argmax()
            answer=reference_plan(table,cost,**{('n' if action==1 else 'v'):z})['scores']
            np.testing.assert_allclose(answer[k]-answer['STOP'],out.later[action][i,z],atol=1.e-11)
