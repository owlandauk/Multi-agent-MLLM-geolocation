from potential32 import *
def robust(b,x,p,q,now,n):
    stable=x[:,7]
    movement=x[:,2]
    strength=x[:,5]
    signal=now-(immediate(b,True,True)+5*first_wave(b))
    gap=q-now
    for name,w in [('stable',stable),('net',stable-movement),('success',.5*(stable+strength)),
                   ('changed',stable+x[:,6]),('risk',stable-x[:,10]),('local',stable-x[:,4])]:
        for label,offset in [('center',.2*w),('down',.2*np.minimum(w,0)),('up',.2*np.maximum(w,0)),('signal',signal*w)]:
            yield (name,label),q+offset,now+offset,n
if __name__=='__main__':test32(robust)
