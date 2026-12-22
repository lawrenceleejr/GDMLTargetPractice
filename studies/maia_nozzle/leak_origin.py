import sys; sys.path.insert(0,'.')
import numpy as np, shadow as S, occupancy as occ, round2 as r2, nozzle as nzm, json, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
n=int(np.load(r2.STAGEA/'fixed.npz')['n_events']); tb=occ.bunch_times(r2.SRC/'source.hepmc'); K4=nzm.Nozzle()
E030=json.loads(sys.argv[1]) if len(sys.argv)>1 else None
def go(name,rec,pts):
    zz=np.arange(0,600,.05); z0=pts[0][0]
    rin=np.array([nzm._interp(pts,z) if z0<=z<=pts[-1][0] else (K4.r_bore(z) if 200<z<=595 else 99) for z in zz]); rout=np.array([K4.r_out(max(z,6)) for z in zz])
    d=rec; R=np.sqrt(d['cx_x']**2+d['cx_y']**2+d['cx_z']**2); dt=d['cx_t']-tb[d['cx_event'].astype(int)]-R/S.C
    q=np.where((abs(dt)<1)&(abs(d['cx_pdg'])==22)&(d['cx_ke']>.5))[0]
    P=np.stack([d['cx_p'+c][q] for c in 'xyz']); u=P/np.linalg.norm(P,axis=0); X=np.stack([d['cx_'+c][q]/10 for c in 'xyz'])
    zs=np.full(len(q),np.nan); s=np.concatenate([np.arange(0.02,30,.05),np.arange(30,620,.25)])
    for a in range(0,len(q),4000):
        b=slice(a,a+4000); Y=X[:,b,None]-u[:,b,None]*s; r=np.hypot(Y[0],Y[1]); az=abs(Y[2])
        i=np.clip((az/.05).astype(int),0,len(zz)-1); ins=(az>=z0)&(az<595)&(r>=rin[i])&(r<=rout[i]); j=ins.argmax(1)
        zs[b]=np.where(ins.any(1),Y[2][np.arange(len(j)),j],np.nan)
    reach=occ._reaches(*(d['cx_'+c][q] for c in('x','y','z','px','py','pz')),occ.ECAL_B)|occ._reaches(*(d['cx_'+c][q] for c in('x','y','z','px','py','pz')),occ.ECAL_E)
    print('==',name,len(q),'reach ECAL',reach.sum()); bins=[-600,-110,-60,-30,-15,0,15,20,25,30,40,60,110,600]
    f=u[2]>0
    for lab,m in [('all',reach),('pz>0',reach&f),('pz<0',reach&~f)]: print('  %-5s'%lab,*('%6d'%h for h in np.histogram(zs[m],bins)[0]))
    print('  zbins',bins)
L=lambda p:dict(np.load(p+'/result.npz',allow_pickle=True))
k4=[(6,1.),(15,.6),(100,.3),(200,K4.r_bore(200))]
t=json.loads(str(L('work/runs_ir_maps/e030')['params']))['tip']
e0=[(t['z_tip'],t['r_mouth'])]+[(z,t['r%d'%z]) for z in(15,30,50,75,100)]+[(100.01,.3),(200,K4.r_bore(200))]
go('k4geo',L('work/runs_ir_maps/k4geo'),k4); go('e030',L('work/runs_ir_maps/e030'),e0)
for s in('shadow100','shadow125','trap100','shadow100_8'): go(s,L('work/shadow/'+s),S.DESIGNS[s].points)
