"""r(z) of every stage-A particle crossing |z| < 2 m, through MAIA's solenoid
field and no material (writes work/tz.npz, work/rays.npz; about a minute).
Which of them a bore stops, and where, is then a comparison: shadow_fig.py.

    python3 shadow_rays.py && python3 shadow_fig.py work/rays.npz
"""
import numpy as np
from hepmc_io import read_events
fx=np.load('work/stageA3/fixed.npz');idx=fx['index']
out={k:[] for k in('ev','pdg','px','py','pz','e','m','x','y','z','t')}
for i,e in enumerate(read_events('work/stageA3/tipzone.hepmc')):
    for p in e['particles']:
        out['ev'].append(idx[i])
        for k in out:
            if k!='ev': out[k].append(p[k])
np.savez('work/tz.npz',**{k:np.array(v) for k,v in out.items()})

d=np.load('work/tz.npz');ke=d['e']-d['m'];r=np.hypot(d['x'],d['y'])
k=(r<6.2)&(ke>5)&(np.abs(d['pdg'])!=2112)&(d['pz']>0)
x,y,z,px,py,pz=[d[c][k].copy() for c in('x','y','z','px','py','pz')]
pdg=d['pdg'][k];q=np.where(np.abs(pdg)==11,-np.sign(pdg),0.)
q=np.where(np.isin(np.abs(pdg),(211,321,2212)),np.sign(pdg),q)
print(len(x),'traced; energy fraction kept',ke[k].sum()/ke[r<6.2].sum())
R2=1678.**2;L=2307.;s0=5*np.sqrt(L*L+R2)/(2*L)
Bz=lambda z:s0*((z+L)/np.sqrt((z+L)**2+R2)-(z-L)/np.sqrt((z-L)**2+R2))
dB=lambda z:s0*R2*(((z+L)**2+R2)**-1.5-((z-L)**2+R2)**-1.5)
dz=2.0;Z=np.arange(-2000,2000+dz,dz);zg=[];rows=[]
x+=(Z[0]-z)*px/pz;y+=(Z[0]-z)*py/pz;alive=np.ones(len(x),bool);c=.299792458 # MeV/(T mm)
for i,zz in enumerate(Z):
    if i%5==0:
        zg.append(zz);rows.append(np.where(alive,np.hypot(x,y),1e3).astype(np.float32))
    # half radial kick (z-dependent), full Bz rotation, half kick
    zm=zz+dz/2
    def kick(h):
        b=-.5*dB(zm)
        bx,by=b*x,b*y;f=q*c*h/np.maximum(pz,1e-3)
        dpx=f*(-pz*by);dpy=f*(pz*bx);dpz=f*(px*by-py*bx)   # q v x B, Bx,By only
        return dpx,dpy,dpz
    a,b_,g=kick(dz/2);px+=a;py+=b_;pz+=g
    w=-q*c*Bz(zm)*dz/np.maximum(pz,1e-3) # rotation of pT
    s,co=np.sin(w),np.cos(w);so=np.where(abs(w)>1e-9,s/np.where(abs(w)>1e-9,w,1),1);cc=np.where(abs(w)>1e-9,(1-co)/np.where(abs(w)>1e-9,w,1),0)
    x+=dz/np.maximum(pz,1e-3)*(px*so-py*cc);y+=dz/np.maximum(pz,1e-3)*(px*cc+py*so)
    px,py=px*co-py*s,px*s+py*co
    a,b_,g=kick(dz/2);px+=a;py+=b_;pz+=g
    alive&=pz>1e-2
np.savez('work/rays.npz',r=np.array(rows).T,z=np.array(zg),ke=ke[k],pdg=pdg,ev=d['ev'][k])
print('reflected',(~alive).sum())
