import math
import torch
from torch import nn
import torch.nn.functional as F
from .models import Base, head

STEP = math.pi / 6


class ROILightRADv2(Base):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(160, 1, 1), nn.Sigmoid())
        self.angles = nn.ModuleList(head(164, 24) for _ in range(3))
        self.rad = head(165, 2)

    def forward(self, x, m):
        f = self.cnn(x)
        h = self.pool(f * self.gate(f)).flatten(1)
        inputs = torch.cat([h, m[:, :4]], 1)
        return tuple(a(inputs) for a in self.angles) + (self.rad(torch.cat([h, m], 1)),)


def expected_trig(a):
    p = a[:, :12].softmax(1)
    theta = a[:, 12:] + torch.arange(12, device=a.device, dtype=a.dtype) * STEP
    return (p * theta.sin()).sum(1), (p * theta.cos()).sum(1)


def thrust_loss(roll, pitch, R):
    sr, cr = expected_trig(roll)
    sp, cp = expected_trig(pitch)
    axis = F.normalize(torch.stack([sp * cr, -sr, cp * cr], 1))
    return (1 - (axis * R[:, :, 2]).sum(1)).mean()


def yaw_loss(a, j, res):
    bins = (j[:, None] + j.new_tensor([0, 3, 6, 9])) % 12
    w = a.new_tensor([.64, .12, .12, .12])
    ce = -a[:, :12].log_softmax(1).gather(1, bins)
    err = F.smooth_l1_loss(a[:, 12:].gather(1, bins), res[:, None].expand_as(ce), reduction='none')
    return ((ce + err) * w).sum(1).mean()


def loss_v2(model, x, m, r, R, z):
    *angles, rad = model(x, m)
    delta, s = rad.unbind(1)
    total = (1.4142 * (-s).exp() * (m[:, 4] + delta - z).abs() + s).mean()
    for i, (a, t) in enumerate(zip(angles, r.unbind(1))):
        idx = torch.floor(t / STEP + .5).long()
        res, j = t - idx * STEP, idx % 12
        if i == 2:
            total = total + yaw_loss(a, j, res)
        else:
            total = total + F.cross_entropy(a[:, :12], j)
            total = total + F.smooth_l1_loss(a[:, 12:].gather(1, j[:, None]).flatten(), res)
    return total + 1.5 * thrust_loss(*angles[:2], R)
