import os
import sys
import time
import json
import hashlib
from .isolation import ROOT, OUT, snapshot

V = OUT / 'v2'
V.mkdir(exist_ok=True)
os.environ.update(TMP=str(V), TEMP=str(V), MPLCONFIGDIR=str(V), OPENBLAS_NUM_THREADS='1')
sys.path.append(str(ROOT.parent / 'deps'))
import torch
import numpy as np
from .quad_renderer import samples, cv2, rpy_xyz_to_R
from .models_v2 import ROILightRADv2, loss_v2

cv2.setNumThreads(1)


def inventory():
    files = snapshot()
    for p in OUT.parent.rglob('*'):
        if p.is_file() and V not in p.parents and p.name not in (
                'models_v2.py', 'train_v2.py', 'run_v2_ablation.py', 'test_v2.py', 'plots_v2.py'):
            files[str(p.relative_to(ROOT))] = [p.stat().st_mtime_ns, p.stat().st_size,
                                             hashlib.sha256(p.read_bytes()).hexdigest()]
    return files


def images(im):
    return (torch.from_numpy(np.array(im)).permute(0, 3, 1, 2).float() - 120) / 64


def train():
    if not (V / 'before.json').exists():
        (V / 'before.json').write_text(json.dumps(inventory()))
    torch.set_num_threads(6)
    im, m, _, _, p, r, clips, frames = zip(*samples())
    with np.load(OUT / 'training_ids.npz') as ids:
        np.testing.assert_array_equal(ids['clip'], clips)
        np.testing.assert_array_equal(ids['frame'], frames)
    data = [images(im)] + [torch.tensor(np.array(v), dtype=torch.float32)
                           for v in (m, r, [rpy_xyz_to_R(*a) for a in r], np.array(p)[:, 2])]
    for epochs, name in [(20, 'C_v2_e20'), (30, 'C_v2')]:
        torch.manual_seed(421)
        net = ROILightRADv2().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=.002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        gen = torch.Generator().manual_seed(22)
        start = time.perf_counter()
        history = []
        for epoch in range(epochs):
            total = 0
            for idx in torch.randperm(1600, generator=gen).split(64):
                opt.zero_grad(set_to_none=True)
                loss = loss_v2(net, *(v[idx] for v in data))
                loss.backward()
                opt.step()
                total += loss.item()
            schedule.step()
            history.append(total / 25)
            seconds = time.perf_counter() - start
            print(name, epoch + 1, history[-1], seconds, flush=True)
        torch.save(net.state_dict(), V / (name + '.pt'))
        (V / (name + '.json')).write_text(json.dumps(dict(seconds=seconds, loss=history)))


if __name__ == '__main__':
    train()
