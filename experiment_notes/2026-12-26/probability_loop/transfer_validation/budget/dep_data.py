"""Archived replay splits. Use the original cohorts for development."""
import cross_base
from cross_base import DS, COMB, np, pick, Path
from rel_post import revised
from adv_screen import feat
from rel_model import channels
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[3]/'.replay_cache'/'geo_pomdp_budget'

def get(ds,c,part='original'):
    cross_base.DIR = ROOT if part=='original' else ROOT/part
    return cross_base.load(ds,c)

def base(b):
    s, k = revised(b)[2*b.v,b.i],revised(b)[2*b.v+1,b.i]
    b.s,b.k=s,k
    b.start=b.hit[b.i,s]
    b.delta=b.hit[b.i,k]-b.start
    return b

def old(b):
    r=channels(*feat(b,b.v))
    return {k:pick(b,r[k],b.pool,b.limit) for k in ('gain_inactive','neutral','consensus','agreement')}
