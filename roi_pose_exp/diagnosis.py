"""Offline oracle check. Ground truth never enters the evaluated filters."""
import numpy as np
import json
from dynamic_rad import compute_dual_axis_rad_depth,rpy_xyz_to_R
from .quad_renderer import SIZE,F
from .isolation import OUT

def diagnose():
    result={}
    for file in OUT.glob('*_seq.npz'):
        a=np.load(file)
        mask=~a['gap']
        g=a['gt'][mask]
        m=a['meta'][mask]
        delta=a['C_raw'][mask,2]-m[:,4]
        result[file.stem]={}
        for tag in ['gt','C_raw','C_dyn']:
            z=np.array([compute_dual_axis_rad_depth(rpy_xyz_to_R(*v[3:]),SIZE,
                40*np.exp(w[2:4]),F,F)['z_rad_dual'] for v,w in zip(a[tag][mask],m)])
            err=z+delta-g[:,2]
            result[file.stem][tag]=dict(dual_plus_delta_mae_m=float(abs(err).mean()),
                bias_m=float(err.mean()),dual_only_mae_m=float(abs(z-g[:,2]).mean()))
    (OUT/'geometry_diagnostic.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    diagnose()
