import os,sys,time,json
from .isolation import ROOT,OUT
os.environ.update(TMP=str(OUT),TEMP=str(OUT),MPLCONFIGDIR=str(OUT),OPENBLAS_NUM_THREADS='1')
sys.path.append(str(ROOT.parent/'deps'))
import torch
import numpy as np
from .quad_renderer import samples,cv2,rpy_xyz_to_R
from .models import MODELS,loss
torch.set_num_threads(6)
cv2.setNumThreads(1)

def images(im):
    return (torch.from_numpy(np.array(im)).permute(0,3,1,2).float()-120)/64

def train():
    im,m,k,_,p,r,b,i=zip(*samples())
    np.savez(OUT/'training_ids.npz',clip=b,frame=i)
    data=[images(im)]+[torch.tensor(np.array(v),dtype=torch.float32) for v in (m,k,r,[rpy_xyz_to_R(*a) for a in r],np.array(p)[:,2])]
    for name,cls in dict(**MODELS,D=MODELS["C"]).items():
        if "--ablate" in sys.argv and name!="D": continue
        torch.manual_seed(421)
        net=cls().to(memory_format=torch.channels_last)
        net.no_gate=name=="D"
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20)
        gen=torch.Generator().manual_seed(22)
        start=time.perf_counter()
        history=[]
        for epoch in range(20):
            total=0
            for idx in torch.randperm(1600,generator=gen).split(64):
                opt.zero_grad(set_to_none=True)
                l=loss(net,name,*(v[idx] for v in data))
                l.backward()
                opt.step()
                total+=l.item()
            schedule.step()
            history.append(total/25)
            seconds=time.perf_counter()-start
            print(name,epoch+1,history[-1],seconds,flush=True)
        torch.save(net.state_dict(),OUT/(name+'.pt'))
        (OUT/(name+'.json')).write_text(json.dumps(dict(seconds=seconds,loss=history)))
if __name__=='__main__':
    if '--eval' not in sys.argv:
        train()
    if '--train' not in sys.argv:
        from .evaluate import evaluate
        evaluate(images)

