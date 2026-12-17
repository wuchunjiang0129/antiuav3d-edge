import torch
from torch import nn
import torch.nn.functional as fn
import math

def backbone():
    layers=[]
    c=3
    for out,k,s in [(32,4,4),(64,3,2),(64,3,1),(128,3,2),(128,3,1),(160,3,2)]:
        layers.extend([nn.Conv2d(c,out,k,s,int(k==3),bias=False),nn.BatchNorm2d(out),nn.ReLU()])
        c=out
    return nn.Sequential(*layers)

def head(n,out):
    return nn.Sequential(nn.Linear(n,128),nn.ReLU(),nn.Linear(128,out))

class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=backbone()
        self.pool=nn.AdaptiveAvgPool2d(1)
    def features(self,x):
        return self.pool(self.cnn(x)).flatten(1)

class Direct6DCNN(Base):
    def __init__(self):
        super().__init__()
        self.pose=head(164,10)
    def forward(self,x,m):
        return self.pose(torch.cat([self.features(x),m],1))

class KeypointPnPCNN(Base):
    def __init__(self):
        super().__init__()
        self.pose=head(160,18)
    def forward(self,x):
        return self.pose(self.features(x)).reshape(-1,6,3)

class ROILightRAD(Base):
    def __init__(self):
        super().__init__()
        self.gate=nn.Sequential(nn.Conv2d(160,1,1),nn.Sigmoid())
        self.angles=nn.ModuleList([head(160,24) for _ in range(3)])
        self.rad=head(165,2)
    def forward(self,x,m):
        f=self.cnn(x)
        h=self.pool(f if getattr(self,"no_gate",False) else f*self.gate(f)).flatten(1)
        return tuple(a(h) for a in self.angles)+(self.rad(torch.cat([h,m],1)),)

def rot(y):
    a,b=y[:,:3],y[:,3:6]
    x=fn.normalize(a)
    z=fn.normalize(torch.linalg.cross(x,b))
    return torch.stack([x,torch.linalg.cross(z,x),z],2)

def loss(model,name,x,m,key,r,R,z):
    if name=='A':
        y=model(x,m[:,:4])
        return (rot(y)-R).abs().mean()+.15*(y[:,9]*10-z).abs().mean()+(y[:,6:9]-x.new_tensor([.42,.42,.16])).abs().mean()
    if name=='B':
        y=model(x)
        visible=(key.abs()<1).all(2).float()
        return fn.smooth_l1_loss(y[:,:,:2],key,beta=.05)+.02*fn.binary_cross_entropy_with_logits(y[:,:,2],visible)
    *angles,rad=model(x,m)
    delta,s=rad.unbind(1)
    total=(1.4142*(-s).exp()*(m[:,4]+delta-z).abs()+s).mean()
    for a,t in zip(angles,r.unbind(1)):
        step=math.pi/6
        idx=torch.floor(t/step+.5).long()
        res=t-idx*step
        j=idx%12
        total=total+fn.cross_entropy(a[:,:12],j)+fn.smooth_l1_loss(a[:,12:].gather(1,j[:,None])[:,0],res)
    return total

MODELS=dict(A=Direct6DCNN,B=KeypointPnPCNN,C=ROILightRAD)

