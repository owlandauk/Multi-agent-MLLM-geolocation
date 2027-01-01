"""Recompute coordinates from purchased 7B records only, then score."""
from stress42 import *
import connect_bellman as conn

def verify(policy=primary):
    previous=conn.allocation
    try:
        conn.allocation=lambda ds,adaptive=True:allocate(ds,policy(ds))[0]['plan']
        conn.verify(sets)
    finally:
        conn.allocation=previous

if __name__=='__main__':verify()
