import json,time
from collections import Counter
import numpy as np
import torch,onnx,onnxruntime as ort
from .models import MODELS,rot
from .quad_renderer import KP,SIZE,GAP,F,cv2,samples,project
from .isolation import ROOT,OUT
from dynamic_rad import (P_L2C,DynamicRADObservation,DynamicRADESKF,
                         R_to_rpy_xyz,rpy_xyz_to_R,decode_angle_bins_with_prior)
from dynamic_rad.eval_benchmark import score_frames,pack

BAN={'GridSample','CumSum','Einsum','ReduceLogSumExp','RoiAlign','ScatterND','If'}
def args(name,x,m):
    return (x,) if name=='B' else (x,m[:,:4] if name=='A' else m)

def audit(net,name,inputs):
    counts={}
    def hook(key):
        def count(mod,inp,out):
            counts[key]=out.numel()*mod.weight[0].numel()
        return count
    handles=[layer.register_forward_hook(hook(key)) for key,layer in net.named_modules()
             if isinstance(layer,(torch.nn.Conv2d,torch.nn.Linear))]
    ref=net(*inputs)
    for h in handles: h.remove()
    path=OUT/(name+'.onnx')
    torch.onnx.export(net,inputs,str(path),opset_version=17,input_names=['roi','metadata'][:len(inputs)],
                      output_names={'A':['rotation6_size_depth10'],'B':['keypoints'],'C':['roll_24','pitch_24','yaw_24','delta_logsigma']}[name])
    graph=onnx.load(str(path))
    onnx.checker.check_model(graph)
    ops=Counter(n.op_type for n in graph.graph.node)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    session=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    out=session.run(None,{i.name:t.numpy() for i,t in zip(session.get_inputs(),inputs)})
    diff=max(float(abs(a.numpy()-b).max()) for a,b in zip(ref if isinstance(ref,tuple) else [ref],out))
    assert diff<1e-4 and not BAN.intersection(ops)
    return dict(params=sum(p.numel() for p in net.parameters()),macs=sum(counts.values()),
                gmac=sum(counts.values())/1e9,macs_by_layer=counts,ops=ops,blocked=0,ort_max_abs=diff,
                modules={k:dict(params=sum(p.numel() for p in v.parameters()),macs=sum(c for n,c in counts.items() if n.startswith(k+'.'))) for k,v in net.named_children()})

# P_L2C has determinant -1. Reflect the object once to give OpenCV a proper rotation.
J=np.diag([1.,1.,-1.])
def pnp(uv):
    for method in (cv2.SOLVEPNP_SQPNP,cv2.SOLVEPNP_ITERATIVE):
        try:
            ok,w,t=cv2.solvePnP(KP@J,np.ascontiguousarray(uv,dtype=float),np.diag([F,F,1.]),None,flags=method)
            if ok and np.isfinite(np.r_[w.ravel(),t.ravel()]).all():
                R=P_L2C.T@cv2.Rodrigues(w)[0]@J
                if (KP@(P_L2C@R)[2]+t[2,0]>.05).all():
                    return t.ravel(),R
        except cv2.error:
            pass
    return None

def decode(name,y,m,step):
    uv=m[:2]*F
    extra={}
    if name=='B':
        result=pnp(uv+y.numpy()[0,:,:2]*64*step)
        if result is None: return None,None
        p,R=result
        uv=F*p[:2]/p[2]
    else:
        if name=='A':
            R=rot(y)[0].numpy().astype(float)
            z=float(y[0,9])*10
        else:
            a,b,c,rad=[v.numpy()[0].astype(float) for v in y]
            R=rpy_xyz_to_R(*[decode_angle_bins_with_prior(v)['theta_map'] for v in (a,b,c)])
            z=m[4]+rad[0]
            extra=dict(roll_24=a,pitch_24=b,yaw_24=c,log_sigma_depth=rad[1],lwh=SIZE,
                       box_wh_px=40*np.exp(m[2:4]),z_geo=m[4],z_delta=rad[0])
        if z<=.05: return None,None
        p=np.r_[m[:2],1]*z
    return pack(p,R),DynamicRADObservation(uv,p[2],R_to_rpy_xyz(R),fx=F,fy=F,**extra)

def save(file,obj):
    (OUT/file).write_text(json.dumps(obj,indent=2,allow_nan=False))

@torch.no_grad()
def evaluate(images):
    torch.set_num_threads(1)
    nets={}
    report=dict(training={},audit={},sequences={},epochs=20,batch=64,train_threads=6,inference_threads=1)
    for name,cls in dict(**MODELS,D=MODELS['C']).items():
        net=cls().eval()
        net.no_gate=name=='D'
        net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True))
        nets[name]=net
        report['training'][name]=json.loads((OUT/(name+'.json')).read_text())
    report['abc_seconds']=sum(report['training'][n]['seconds'] for n in MODELS)
    panels=[]
    for seq,d in zip(('near_seq','mid_seq','far_seq'),(6,12,21)):
        im,m,key,step,p,r,k,i=zip(*samples(False,d))
        gt=np.column_stack([p,r])
        meta=torch.tensor(np.array(m),dtype=torch.float32)
        gap=np.isin(np.arange(120),list(GAP))
        tracks,times,invalid,gates={},{},{},{}
        for name,net in nets.items():
            inputs=args(name,images(im[:1]),meta[:1])
            if d==6 and name!='D': report['audit'][name]=audit(net,name,inputs)
            for _ in range(6): net(*inputs)
            for mode in ('raw','dyn'):
                tag=name+'_'+mode
                filt=DynamicRADESKF()
                track=np.full_like(gt,np.nan)
                elapsed=[]
                bad=0
                gated=np.zeros(3,int)
                for j in range(120):
                    start=time.perf_counter()
                    raw=obs=None
                    if not gap[j]:
                        y=net(*args(name,images(im[j:j+1]),meta[j:j+1]))
                        raw,obs=decode(name,y,m[j],step[j])
                        bad+=int(obs is None)
                    if mode=='dyn':
                        res=filt.step(obs,1/30)
                        gated+=[res.uv_gated,res.depth_gated,res.rot_gated]
                        if res.initialized: track[j]=pack(res.state.p_cam,res.state.R_local)
                    elif raw is not None:
                        track[j]=raw
                    elapsed.append(1000*(time.perf_counter()-start))
                tracks[tag]=track
                times[tag]=np.array(elapsed)
                invalid[tag]=100*bad/116
                gates[tag]=gated.tolist()
        common=~gap & np.logical_and.reduce([np.isfinite(v).all(1) for n,v in tracks.items() if n[0]!='D'])
        def score(n,mask):
            s=score_frames(gt,tracks[n],times[n],mask)
            s['available']=int(np.isfinite(tracks[n][mask]).all(1).sum())
            s['frames']=int(mask.sum())
            return s
        result={n:dict(common=score(n,common),detections=score(n,~gap),gap=score(n,gap),
                       invalid_pct=invalid[n],gated_uv_depth_rotation=gates[n]) for n in tracks}
        result['width_mean_px']=float(np.mean(40*np.exp(np.array(m)[:,2])))
        result['geo_init_mae_m']=float(abs(np.array(m)[~gap,4]-gt[~gap,2]).mean())
        report['sequences'][seq]=result
        np.savez(OUT/(seq+'.npz'),gt=gt,meta=m,clip=k,frame=i,gap=gap,common=common,**tracks)
        panels.append((seq,im,m,step,gt,tracks))
    profile=json.loads((ROOT/'outputs/baseline_smoke/profile.json').read_text())
    c=report['audit']['C']
    save('monouav3d_reuse_audit.json',dict(full=dict(params=profile['total'],macs=profile['total_macs'],
        blocked=profile['compatibility']['unsupported_2_3_2']),roi=c,params_ratio=profile['total']/c['params'],
        mac_ratio=profile['total_macs']/c['macs'],scope='Static ONNX only. Detector, tracker and CPU postprocessing excluded.'))
    save('experiment_metrics.json',report)
    from .diagnosis import diagnose
    diagnose()
    from .plots import plot
    plot(report,panels)

