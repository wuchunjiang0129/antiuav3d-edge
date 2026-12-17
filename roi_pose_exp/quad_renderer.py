import cv2
import numpy as np
from functools import lru_cache
from dynamic_rad import P_L2C, rpy_xyz_to_R
from .isolation import ROOT

F=1050.
SIZE=np.array([.42,.42,.16])
MOT=np.array([[.131*i,.131*j,.049] for i,j in [(1,1),(1,-1),(-1,-1),(-1,1)]])
KP=np.vstack((MOT,[0,0,0],[.091,0,-.024]))
FILES=[sorted((ROOT/'outputs/dynamic_rad_eval'/d).glob('*.jpg'))[:30] for d in ('real_aerial_clip','real_clip')]
GAP=range(58,62)
@lru_cache(None)
def background(k,i):
    return cv2.imread(str(FILES[k][i]))

def flight(t,d):
    w=np.array([1.55,1.9,2.1])
    a=np.array([1.35,.52,.57])*np.sin(w*t)
    v=np.array([1.35,.52,.57])*w*np.cos(w*t)
    force=-w*w*a+.12*v-[0,9.81,0]
    yaw=1.46*t-.55
    x,y,z=rpy_xyz_to_R(0,0,yaw).T@P_L2C.T@force
    return a+[0,0,d],np.array([np.arctan2(-y,np.hypot(x,z)),np.arctan2(x,z),yaw])

def project(points,p,R):
    q=points@(P_L2C@R).T+p
    return F*q[:,:2]/q[:,2:]

def geometry():
    parts=[]
    def box(c,s,b):
        corners=np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])
        for axis in range(3):
            for sign in (-1,1):
                pts=c+corners[corners[:,axis]==sign]*np.array(s)/2
                parts.append((pts,b+axis*13+sign*8,'face'))
    box([0,0,0],[.134,.112,.075],61)
    box([.078,0,-.024],[.026,.047,.043],110)
    box([.091,0,-.024],[.002,.026,.026],19)
    for j in [-1,1]:
        box([0,j*.055,-.075],[.17,.011,.01],43)
        for i in [-1,1]:
            parts.append((np.array([[i*.045,j*.038,-.02],[i*.06,j*.055,-.075]]),48,'leg'))
    t=np.arange(32)*np.pi/16
    for m in MOT:
        parts.append((np.array([[0,0,0],m]),53,'arm'))
        box(m,[.032,.032,.038],40)
        parts.append((m+np.stack([.079*np.cos(t),.079*np.sin(t),0*t+.021],1),24,'disc'))
    return parts
PARTS=geometry()
POINTS=np.vstack([x[0] for x in PARTS])
CUT=np.cumsum([len(x[0]) for x in PARTS])[:-1]

def render(p,rpy,rng,k,i):
    R=rpy_xyz_to_R(*rpy)
    uv=project(POINTS,p,R)
    wh=np.ptp(uv,axis=0)
    center=(uv.max(0)+uv.min(0))/2+wh*rng.uniform(-.05,.05,2)
    scale=rng.uniform(.95,1.05)
    box=wh*scale
    step=max(1.,max(box)/112)
    meta=np.r_[center/F,np.log(box/40),F*.47/box[0]]
    bg=background(k,i)
    y,x=[rng.integers(0,v-128+1) for v in bg.shape[:2]]
    im=cv2.resize(bg[y:y+128,x:x+128],(256,256))
    polys=np.split(np.rint(((uv-center)/step+64)*2).astype('int32'),CUT)
    depth=(POINTS@(P_L2C@R)[2])
    order=np.argsort([a.mean() for a in np.split(depth,CUT)])[::-1]
    gain=rng.uniform(.72,1.36)
    for j in order:
        _,b,kind=PARTS[j]
        c=int(b*gain)
        color=(c+5,c+2,c)
        poly=polys[j]
        if kind in ('leg','arm'):
            cv2.line(im,*poly,color,max(1,round((.012 if kind=='leg' else .024)*2*F/p[2]/step)))
        elif kind=='disc':
            a,h,w,l=cv2.boundingRect(poly)
            sub=im[h:h+l,a:a+w]
            tmp=sub.copy()
            cv2.fillConvexPoly(tmp,poly-[a,h],color)
            cv2.addWeighted(tmp,.29,sub,.71,0,sub)
        else:
            cv2.fillConvexPoly(im,cv2.convexHull(poly),color)
    im=cv2.resize(im,(128,128),interpolation=cv2.INTER_AREA)
    im=cv2.GaussianBlur(im,(5,5),rng.uniform(.35,.92))
    if rng.random()<.25:
        im=cv2.filter2D(im,-1,np.ones((1,3))/3)
    im=cv2.convertScaleAbs(im,alpha=rng.uniform(.8,1.15),beta=rng.uniform(-12,12))
    key=(project(KP,p,R)-center)/step/64
    return im,meta,key,step

def samples(train=True,d=0):
    rng=np.random.default_rng(821+d)
    for n in range(1600 if train else 120):
        k=int(rng.integers(2)) if train else (n//30)%2
        i=int(rng.integers(20)) if train else 20+n%(len(FILES[k])-20)
        if train:
            p=rng.uniform(-1,1,3)*[1.8,.8,10]+[0,0,14]
            r=rng.uniform(-1,1,3)*np.radians([40,40,180])
        else:
            p,r=flight(n/30,d)
        im,m,key,step=render(p,r,rng,k,i)
        yield im,m,key,step,p,r,k,i
