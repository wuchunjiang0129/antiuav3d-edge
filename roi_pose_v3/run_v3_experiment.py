import json, sys, time, types
from . import ROOT, OUT
from .models_v3 import ROILightRADv3, objective
import numpy as np
import torch
import cv2
from roi_pose_exp import quad_renderer as qr
from scipy.spatial.transform import Rotation

OLD = ROOT/'roi_pose_exp/outputs'
cv2.setNumThreads(1)

def samples(high,*args):
    if not high:
        return qr.samples(*args)
    # Private renderer namespace keeps painter order, occlusion and RNG identical.
    env = dict(vars(qr))
    env['PARTS'] = [(pts, 250 if 6<=i<18 else b,kind)
                    for i,(pts,b,kind) in enumerate(qr.PARTS)]
    for func in (qr.render,qr.samples):
        env[func.__name__] = types.FunctionType(func.__code__,env,func.__name__,func.__defaults__)
    return env['samples'](*args)

def inputs(im,m):
    return ((torch.from_numpy(np.array(im)).permute(0,3,1,2).float()-120)/64,
            torch.tensor(np.array(m),dtype=torch.float32))

def train(name):
    torch.set_num_threads(6)
    im,m,_,_,p,r,k,i = zip(*samples(name=='high'))
    with np.load(OLD/'training_ids.npz') as ids:
        np.testing.assert_array_equal(ids['clip'],k)
        np.testing.assert_array_equal(ids['frame'],i)
    data = (*inputs(im,m),*[torch.tensor(np.array(a),dtype=torch.float32) for a in
              (r,Rotation.from_euler('xyz',r).as_matrix()[:,:,2],np.array(p)[:,2]-np.array(m)[:,4])])
    torch.manual_seed(421)
    net = ROILightRADv3(name=='gap').to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,30)
    gen = torch.Generator().manual_seed(22)
    start = time.perf_counter()
    history = []
    for epoch in range(30):
        total = 0
        for idx in torch.randperm(1600,generator=gen).split(64):
            x,meta,*labels = [v[idx] for v in data]
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x,meta),*labels,harmonic=name!='noharm')
            loss.backward()
            opt.step()
            total += loss.item()/25
        sched.step()
        history.append(total)
        print(name,epoch+1,total,time.perf_counter()-start,flush=True)
    torch.save(net.state_dict(),OUT/(name+'.pt'))
    (OUT/(name+'.json')).write_text(json.dumps(dict(loss=history,seconds=time.perf_counter()-start)))

VARIANTS = ('C_v3','high','gap','noharm')
if __name__=='__main__' and '--eval' not in sys.argv:
    for name in VARIANTS:
        train(name)

from dynamic_rad.eskf import DynamicRADObservation, DynamicRADESKF
from dynamic_rad.prior_decoder import decode_angle_bins_with_prior
from dynamic_rad.so3_math import R_to_rpy_xyz, rpy_xyz_to_R
from collections import Counter
import onnx, onnxruntime as ort

BAN = set('GridSample CumSum Einsum ReduceLogSumExp RoiAlign ScatterND If'.split())
NAMES = ['roll_24','pitch_24','yaw_24','delta_logsigma']
KEYS = ['c4_yaw_mae_deg','yaw_mae_deg','mean_thrust_axis_deg','depth_mae_m']

def load(name):
    net = ROILightRADv3(name=='gap')
    net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True))
    return net.eval()

def audit(net,args):
    counts = {}
    def hook(name):
        def count(layer,inputs,y):
            counts[name] = y.numel()*layer.weight[0].numel()
        return count
    hooks = [l.register_forward_hook(hook(n)) for n,l in net.named_modules()
             if isinstance(l,(torch.nn.Conv2d,torch.nn.Linear))]
    ref = net(*args)
    for h in hooks:
        h.remove()
    path = str(OUT/'C_v3.onnx')
    torch.onnx.export(net,args,path,input_names=['roi','metadata'],output_names=NAMES,opset_version=17)
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    ops = Counter(n.op_type for n in graph.graph.node)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    sess = ort.InferenceSession(path,opt,providers=['CPUExecutionProvider'])
    feed = dict(zip(('roi','metadata'),[v.numpy() for v in args]))
    diff = max(float(abs(a.numpy()-b).max()) for a,b in zip(ref,sess.run(None,feed)))
    for _ in range(20):
        sess.run(None,feed)
    start = time.perf_counter()
    for _ in range(500):
        sess.run(None,feed)
    ms = 2*(time.perf_counter()-start)
    params = sum(p.numel() for p in net.parameters())
    macs = sum(counts.values())
    assert params<=1200000 and macs<=80000000 and diff<1e-4 and not BAN.intersection(ops)
    return dict(params=params,macs=macs,gmac=macs/1e9,macs_by_layer=counts,ops=ops,
                blocked=0,opset=graph.opset_import[0].version,ort_max_abs=diff,ort_cpu_ms=ms)

def score(gt,tr,mask):
    use = mask & np.isfinite(tr).all(1)
    out = dict(frames=int(mask.sum()),available=int(use.sum()))
    if not use.any():
        return dict(out,**dict.fromkeys(KEYS))
    a,b = gt[use],tr[use]
    yaw = np.degrees(a[:,5]-b[:,5])
    u,v = [Rotation.from_euler('xyz',t[:,3:]).as_matrix()[:,:,2] for t in (a,b)]
    thrust = np.degrees(np.arccos(np.clip((u*v).sum(1),-1,1)))
    return dict(out,**dict(zip(KEYS,[float(x.mean()) for x in
        (abs((yaw+45)%90-45),abs((yaw+180)%360-180),thrust,abs(a[:,2]-b[:,2]))])))

def replay(net,x,m,gt,gap,dynamic):
    tracks = {'raw':np.full_like(gt,np.nan)}
    filters = {}
    if dynamic:
        for key in ('dyn','dyn_qinit'):
            filters[key] = DynamicRADESKF()
            tracks[key] = np.full_like(gt,np.nan)
    outputs = [t.numpy().astype(float) for t in net(x[~gap],torch.tensor(m[~gap],dtype=torch.float32))]
    rows = iter(zip(*outputs))
    for i,meta in enumerate(m):
        obs = None
        if not gap[i]:
            a,b,c,rad = next(rows)
            angles = np.array([decode_angle_bins_with_prior(v)['theta_map'] for v in (a,b,c)])
            z = meta[4]+rad[0]
            if z>.05:
                tracks['raw'][i] = np.r_[meta[:2]*z,z,angles]
                obs = DynamicRADObservation(center_uv=meta[:2]*qr.F,depth_z=z,log_sigma_depth=rad[1],
                    rpy_meas=angles,fx=qr.F,fy=qr.F,roll_24=a,pitch_24=b,yaw_24=c)
        for key,filt in filters.items():
            if filt.step(obs,1/30).initialized:
                state = filt.state
                if i==0 and key=='dyn_qinit':
                    r,p,y = R_to_rpy_xyz(state.R_local)
                    q = lambda t: int(np.floor(t/(np.pi/2)+.5))%4
                    state.R_local = rpy_xyz_to_R(r,p,y+(q(gt[0,5])-q(y))*np.pi/2)
                tracks[key][i] = np.r_[state.p_cam,R_to_rpy_xyz(state.R_local)]
    return tracks

@torch.no_grad()
def evaluate():
    torch.set_num_threads(1)
    old = json.loads((OLD/'v2/v2_metrics.json').read_text())
    nets = {n:load(n) for n in VARIANTS}
    report = dict(sequences={},v2_audit=old['audit'],training={n:json.loads((OUT/(n+'.json')).read_text()) for n in nets})
    panels = []
    for seq,d in zip(('near_seq','mid_seq','far_seq'),(6,12,21)):
        result = report['sequences'][seq] = {k:v for k,v in old['sequences'][seq].items() if k in
            ('width_mean_px','C_v2_raw','C_v2_dyn','C_v2_dyn_qinit')}
        tracks = {}
        for high in (False,True):
            im,m,_,steps,p,r,k,i = zip(*samples(high,False,d))
            gt = np.column_stack((p,r))
            gap = np.isin(np.arange(120),list(qr.GAP))
            with np.load(OLD/'v2'/(seq+'.npz')) as data:
                for key,val in dict(gt=gt,meta=m,clip=k,frame=i,gap=gap).items():
                    np.testing.assert_array_equal(val,data[key])
            x,meta = inputs(im,m)
            if not high and d==6:
                report['audit'] = audit(nets['C_v3'],(x[:1],meta[:1]))
            for n in (('high','C_v3') if high else ('C_v3','gap','noharm','high')):
                prefix = ('high_cue' if n=='high' else 'gray_on_high') if high else ('high_on_gray' if n=='high' else n)
                for mode,tr in replay(nets[n],x,np.array(m),gt,gap,prefix in ('C_v3','high_cue')).items():
                    key = prefix+'_'+mode
                    tracks[key] = tr
                    result[key] = {label:score(gt,tr,mask) for label,mask in
                                   [('detections',~gap),('gap',gap),('all',gap|~gap)]}
            panels.append((seq,high,im,steps,gt,tracks['high_cue_raw' if high else 'C_v3_raw']))
        np.savez(OUT/(seq+'.npz'),gt=gt,gap=gap,meta=m,**tracks)
        for key,v in result.items():
            if isinstance(v,dict):
                print(seq,key,*[round(v['detections'][j],4) for j in KEYS])
    print(report['audit'])
    (OUT/'v3_metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    plot(report,panels)

def plot(report,panels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(12,7))
    for ax,key,title in zip(axes.flat,KEYS,['C4 yaw (deg)','Full yaw (deg)','Thrust axis (deg)','Depth (m)']):
        for j,(name,label,color) in enumerate(zip(['C_v2','C_v3','gap','noharm','high_cue'],
                ['v2','v3','Pooled control','No harmonic','White nose'],['#909bab','#007e80','#52488b','#d79536','#d45843'])):
            vals = [r[name+'_raw']['detections'][key] for r in report['sequences'].values()]
            ax.bar(np.arange(3)+(j-2)*.16,vals,.15,label=label,color=color)
        ax.set_xticks(range(3),['Near / 83 px','Mid / 41 px','Far / 24 px'])
        ax.set_title(title,loc='left')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
        if key==KEYS[0]:
            ax.axhline(22.5,ls=':',color='black')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=5)
    fig.suptitle('Raw pose MAE   /   116 detections per sequence',fontsize=16)
    fig.tight_layout(rect=(0,.06,1,.97))
    fig.savefig(OUT/'v2_vs_v3_comparison.png',dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(6,5,figsize=(11,13))
    for row,(seq,high,im,steps,gt,tr) in enumerate(panels):
        for ax,i in zip(axes[row],[0,25,50,75,100]):
            ax.imshow(im[i][:,:,::-1])
            for val,color in [(gt,'#5afdd0'),(tr,'#ff9159')]:
                uv = qr.project(qr.KP[[4,5]],val[i,:3],rpy_xyz_to_R(*val[i,3:]))
                vec = (uv[1]-uv[0])/steps[i]
                ax.arrow(64,64,*vec,color=color,width=.9,head_width=4,length_includes_head=True)
            ax.set_xticks([])
            ax.set_yticks([])
            if row==0:
                ax.set_title('Frame '+str(i))
        axes[row,0].set_ylabel(seq.split('_')[0]+(' / white' if high else ' / gray'))
    fig.suptitle('Projected nose from crop center   /   mint = truth, orange = raw estimate')
    fig.tight_layout()
    fig.savefig(OUT/'v3_rois_overlay.png',dpi=140)
    plt.close(fig)

if __name__=='__main__':
    evaluate()
