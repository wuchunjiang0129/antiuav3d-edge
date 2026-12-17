import math
import torch
from torch import nn
import torch.nn.functional as F

STEP = math.pi/6

def head(n,k):
    return nn.Sequential(nn.Linear(n,128),nn.ReLU(),nn.Linear(128,k))

class ROILightRADv3(nn.Module):
    def __init__(self, gap=False):
        super().__init__()
        self.gap = gap
        layers = []
        c = 3
        for d,k,s in [(32,4,4),(64,3,2),(64,3,1),(128,3,2),(128,3,1),(160,3,2)]:
            layers.extend([nn.Conv2d(c,d,k,s,int(k==3),bias=False),nn.BatchNorm2d(d),nn.ReLU()])
            c = d
        self.cnn = nn.Sequential(*layers)
        self.gate = nn.Sequential(nn.Conv2d(160,1,1),nn.Sigmoid())
        y,x = torch.meshgrid(torch.linspace(-1,1,4),torch.linspace(-1,1,4),indexing='ij')
        self.register_buffer('coords',torch.stack((x,y))[None])
        self.reduce = nn.Sequential(nn.Conv2d(162,32,1),nn.BatchNorm2d(32),nn.ReLU())
        self.angles = nn.ModuleList(head(516,24) for _ in range(3))
        self.rad = head(165,2)

    def forward(self,roi,metadata):
        f = self.cnn(roi)
        f = f*self.gate(f)
        h = F.adaptive_avg_pool2d(f,1).flatten(1)
        pos = self.coords if torch.onnx.is_in_onnx_export() else self.coords.expand(len(f),-1,-1,-1)
        if self.gap:
            f = h[:,:,None,None].expand_as(f)
        flat = self.reduce(torch.cat((f,pos),1)).flatten(1)
        a = torch.cat((flat,metadata[:,:4]),1)
        return tuple(layer(a) for layer in self.angles)+(self.rad(torch.cat((h,metadata),1)),)

def moment(a,k=1):
    t = k*(a[:,12:]+torch.arange(12,device=a.device)*STEP)
    p = a[:,:12].softmax(1)
    return torch.stack(((p*t.cos()).sum(1),(p*t.sin()).sum(1)),1)

def harmonic_loss(a,y):
    target = torch.stack(((4*y).cos(),(4*y).sin()),1)
    return (moment(a,4)-target).square().sum(1).mean()

def thrust_loss(angles,axis):
    (cr,sr),(cp,sp),(cy,sy) = [moment(a).unbind(1) for a in angles]
    pred = torch.stack((cy*sp*cr+sy*sr,sy*sp*cr-cy*sr,cp*cr),1)
    return 1-(F.normalize(pred,dim=1,eps=.15)*axis).sum(1).mean()

def objective(out,r,axis,dz,harmonic=True):
    *angles,rad = out
    delta,s = rad.unbind(1)
    loss = (1.4142*(-s.clamp(-3,3)).exp()*(delta-dz).abs()+s.clamp(-3,3)+.25*(delta-dz).abs()).mean()
    for i,(a,t) in enumerate(zip(angles,r.unbind(1))):
        j = (t/STEP).round().long()
        bins = (j[:,None]+torch.arange(0,12 if i==2 else 1,3,device=t.device))%12
        err = a[:,12:].gather(1,bins)-(t-j*STEP)[:,None]
        ce = -a[:,:12].log_softmax(1).gather(1,bins)
        weights = a.new_tensor([.64,.12,.12,.12]) if i==2 else 1
        loss = loss+((ce+3*err.square())*weights).sum(1).mean()
    yaw = angles[2]
    # Fold four equivalent directions before scoring the three C4 classes.
    folded = yaw[:,:12].reshape(-1,4,3).logsumexp(1)
    label = (r[:,2]/STEP).round().long()%3
    loss = loss+1.5*F.cross_entropy(folded,label)
    if harmonic:
        loss = loss+.35*harmonic_loss(yaw,r[:,2])
    return loss+.25*thrust_loss(angles,axis)


