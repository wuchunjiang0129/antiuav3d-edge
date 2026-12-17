from . import ROOT, OUT
import sys, json, time
import numpy as np
import cv2, torch
from .models_v3 import ROILightRADv3
from torch.nn import functional as F

CACHE = OUT/'teacher.npz'

@torch.inference_mode()
def extract():
    up = ROOT/'upstream/AntiUAV3D'
    sys.path.insert(0,str(up))
    import yaml
    from PIL import Image
    from unittest.mock import patch
    from lib.datasets.antiuav3d_real.image_geometry import get_affine_transform
    from lib.models.monouav3d import build_monouav3d
    from lib.models.monouav3d.ops.functions.ms_deform_attn_func import MSDeformAttnFunction, ms_deform_attn_core_pytorch
    cfg = yaml.safe_load((up/'configs/monouav3d_real_val.yaml').read_text('utf8'))
    cfg['model']['pretrained'] = False
    model = build_monouav3d(cfg).cpu().eval().requires_grad_(False)
    ckpt = ROOT/'checkpoints/monouav3d/val/checkpoint_best.pth'
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=False)['model_state'],strict=True)
    size = tuple(cfg['dataset']['IM_RESIZE'])
    files = sorted((ROOT/'outputs/dynamic_rad_eval/real_aerial_clip').glob('*.jpg'))
    assert len(files)==30
    rows = []
    def cpu(v,shapes,start,loc,weight,step):
        return ms_deform_attn_core_pytorch(v,shapes,loc,weight)
    for path in files:
        im = cv2.imread(str(path))
        h,w = im.shape[:2]
        f = 1050.
        K = torch.tensor([[[f,0,w/2],[0,f,h/2],[0,0,1]]])
        _,inv = get_affine_transform(np.array([w,h])/2,(w,h),size)
        img = Image.fromarray(im[:,:,::-1]).transform(size,Image.Transform.AFFINE,inv.flatten(),Image.Resampling.BILINEAR)
        x = (np.asarray(img)/255.-[.485,.456,.406])/[.229,.224,.225]
        with patch.object(MSDeformAttnFunction,'apply',staticmethod(cpu)):
            out = model(torch.tensor(x.transpose(2,0,1).copy()[None],dtype=torch.float32),K,
                        torch.tensor(inv[None],dtype=torch.float32),None,torch.tensor([[w,h]]))
        scores = out['pred_logits'][0].sigmoid().amax(1)
        q = int(scores.argmax())
        def get(key):
            return out['pred_'+key][0,q].numpy()
        u,v,l,r,t,b = get('boxes')
        center = inv@np.r_[np.array(size)*[u,v],1.]
        wh = abs(inv[:,:2])@(np.array(size)*[l+r,t+b])
        assert min(wh)>0
        step = max(1,max(wh)/112)
        mat = np.column_stack((np.eye(2)*step,center-64*step))
        roi = cv2.warpAffine(im,mat,(128,128),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        meta = np.r_[(center-[w/2,h/2])/f,np.log(wh/40),f*.47/wh[0]]
        z,s = get('depth')[:2]
        rows.append(dict(filename=path.name,roi=roi,metadata=meta,score=float(scores[q]),depth=z,
                         z_delta=get('z_delta')[0],log_sigma_depth=s,
                         **{k+'_24':get(k) for k in ('roll','pitch','yaw')}))
        print(path.name,rows[-1]['score'],z,meta[-1],flush=True)
    np.savez(CACHE,**{k:np.array([r[k] for r in rows]) for k in rows[0]})

if __name__=='__main__':
    torch.set_num_threads(6)
    if not CACHE.exists() or '--refresh' in sys.argv:
        extract()

def distill():
    with np.load(CACHE) as d:
        x = (torch.tensor(d['roi']).permute(0,3,1,2).float()-120)/64
        m,z,s = (torch.tensor(d[k]).float() for k in ('metadata','depth','log_sigma_depth'))
        a = torch.tensor(np.stack([d[k+'_24'] for k in ('roll','pitch','yaw')],1)).float()
        report = dict(train=d['filename'][:20].tolist(),heldout=d['filename'][20:].tolist(),
                      min_confidence=float(d['score'].min()),fx=1050,epochs=50)
    torch.manual_seed(421)
    net = ROILightRADv3().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,50)
    def measure(idx,update=False):
        *heads,rad = net(x[idx],m[idx])
        y = torch.stack(heads,1)
        t = a[idx]
        probs = t[:,:,:12].softmax(-1)
        kl = F.kl_div(y[:,:,:12].log_softmax(-1),probs,reduction='batchmean')/3
        residual = ((y[:,:,12:]-t[:,:,12:]).square()*probs).sum(-1).mean()
        depth = (rad[:,0]+m[idx,4]-z[idx]).abs().mean()
        sigma = (rad[:,1]-s[idx]).abs().mean()
        if update:
            opt.zero_grad()
            (kl+residual+.2*depth+.1*sigma).backward()
            opt.step()
            return
        def angle(v):
            j = v[:,:,:12].argmax(-1)
            return j*30+torch.rad2deg(v[:,:,12:].gather(-1,j[...,None]).squeeze(-1))
        diff = angle(y)-angle(t)
        return dict(kl=float(kl),depth_mae_m=float(depth),logsigma_mae=float(sigma),
                    rpy_mae_deg=((diff+180)%360-180).abs().mean(0).tolist(),
                    c4_yaw_mae_deg=float(((diff[:,2]+45)%90-45).abs().mean()))
    start = time.perf_counter()
    for epoch in range(51):
        if epoch%10==0:
            net.eval()
            with torch.no_grad():
                report[str(epoch)] = dict(train=measure(slice(20)),heldout=measure(slice(20,None)))
            print(epoch,report[str(epoch)],flush=True)
        if epoch<50:
            net.train()
            for idx in torch.randperm(20).split(10):
                measure(idx,True)
            schedule.step()
    report['seconds'] = time.perf_counter()-start
    torch.save(net.state_dict(),OUT/'student.pt')
    (OUT/'distill_smoke_metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':
    distill()
