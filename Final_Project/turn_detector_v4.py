# turn detector - used from V4 to the last version (V5.3) --> running version V5.1

from collections import deque
import numpy as np

class Motion:
    def __init__(self):
        self.q=deque(); self.last=-1.; self.value=None
    def update(self,t,hands):
        if 'Left' in hands and 'Right' in hands:
            l,r=hands['Left'],hands['Right']
            self.q.append((t,np.r_[l[0,:2],r[0,:2],np.linalg.norm(l[9,:2]-l[0,:2]),np.linalg.norm(r[9,:2]-r[0,:2])]))
        while self.q and t-self.q[0][0]>1.: self.q.popleft()
        if len(self.q)<5 or t-self.q[-1][0]>.2 or self.q[-1][0]-self.q[0][0]<.65:
            self.value=None; return None
        if t-self.last<.1: return self.value
        self.last=t
        a=np.array([v for _,v in self.q]); scale=max(float(np.median(a[:,4:])),1e-6)
        d=[np.linalg.norm(np.percentile(x,90,axis=0)-np.percentile(x,10,axis=0))/scale for x in (a[:,:2],a[:,2:4])]
        sep=np.linalg.norm(a[:,:2]-a[:,2:4],axis=1)
        self.value=(float(max(d)),float(min(d)),float(np.ptp(np.percentile(sep,[10,90]))/scale))
        return self.value

def motion_profile(samples):
    m=Motion(); vals=[]
    for t,h in samples:
        v=m.update(t,h)
        if v is not None: vals.append(v)
    if len(vals)<20: return {}
    a=np.asarray(vals); q=np.percentile(a,90,axis=0)
    return {'turn_move':float(np.clip(1.35*q[0],1.1,2.5)), 'turn_sep':float(np.clip(1.25*q[2],.55,1.4)), 'turn_quiet':float(np.clip(q[0]*.85,.55,1.25))}

class TurnDetector:
    def __init__(self,params):
        self.motion=Motion(); self.move=params.get('turn_move',1.5); self.sep=params.get('turn_sep',.8); self.quiet=params.get('turn_quiet',.85)
        self.state='IDLE'; self.since=0.; self.last_big=0.; self.quiet_since=None; self.cooldown=-1.; self.buffer=[]; self.hits=0
    def reset(self,t=0.):
        self.state='IDLE'; self.buffer=[]; self.quiet_since=None; self.cooldown=t+1.5; self.motion=Motion(); self.hits=0
    def step(self,t,hands,raw,stitches,expected,last_stitch,period):
        """Return action and samples. Candidate frames are withheld until resolved."""
        v=self.motion.update(t,hands)
        big=v is not None and v[0]>=self.move and (v[2]>=self.sep or v[1]>=.8*self.move)
        quiet=v is not None and v[0]<=self.quiet and raw is not None
        near=stitches>=max(1,expected-3)
        gap=t-last_stitch
        if self.state=='IDLE':
            if t>=self.cooldown and near and big:
                self.state='CANDIDATE'; self.since=t; self.last_big=t; self.hits=1; self.buffer=[(t,raw)]
                return 'hold',[]
            return 'count',[(t,raw)]
        if self.state=='CANDIDATE':
            self.buffer.append((t,raw))
            if big: self.last_big=t; self.hits+=1
            if t-self.since>=.65 and self.hits>=4 and t-self.last_big<=.35 and gap>=max(.8,.75*period):
                self.state='TURNING'; self.since=t; self.quiet_since=None; self.buffer=[]
                return 'start',[]
            if t-self.since>=2.0 or t-self.last_big>.55:
                b=self.buffer; self.reset(t); return 'replay',b
            return 'hold',[]
        if self.state=='TURNING':
            if quiet:
                if self.quiet_since is None: self.quiet_since=t; self.buffer=[]
                self.buffer.append((t,raw))
                if t-self.quiet_since>=1.0 and t-self.since>=2.0:
                    b=self.buffer; self.reset(t); return 'end',b
            else:
                self.quiet_since=None; self.buffer=[]
            return 'hold',[]
        raise RuntimeError(self.state)
