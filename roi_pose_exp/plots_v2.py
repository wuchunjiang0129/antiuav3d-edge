import numpy as np
from .quad_renderer import cv2,project,rpy_xyz_to_R
from .train_v2 import V as OUT
def plot(report,panels):
    tables(report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('dark_background')
    fig,axs=plt.subplots(2,2,figsize=(14,8))
    fig.patch.set_facecolor('#101827')
    names=['C_v1_raw','C_v1_dyn','C_v1_dyn_fixDepth','C_v2_raw','C_v2_dyn','C_v2_dyn_qinit']
    colors=['#99cfff','#3987e6','#ffcc97','#f58b42','#94f2d8','#23ba99']
    for ax,key,title in zip(axs.flat,['mean_geodesic_deg','mean_thrust_axis_deg','yaw_flip_rate_pct','depth_mae_m'],
        ['Body geodesic error (deg)','Thrust-axis error (deg)','Yaw error > 60 deg (%)','Depth MAE (m)   /   log scale']):
        ax.set_facecolor('#101827')
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.15)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_title(title,loc='left',pad=12)
        for j,name in enumerate(names):
            vals=[s[name]['detections'][key] for s in report['sequences'].values()]
            bars=ax.bar(np.arange(3)+(j-2.5)*.145,vals,.134,color=colors[j],label=name)
            ax.bar_label(bars,fmt='%.1f' if key!='depth_mae_m' else '%.2f',fontsize=8,padding=3)
        ax.set_xticks(range(3),['Near   /   83 px','Mid   /   41 px','Far   /   24 px'])
        if key=='depth_mae_m':
            ax.set_yscale('log')
            ax.set_ylim(.15,5)
        else: ax.set_ylim(0,ax.get_ylim()[1]*1.09)
    fig.suptitle('ROI pose   /   detections',x=.054,ha='left',fontsize=20)
    fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='upper right',ncol=3,frameon=False)
    fig.tight_layout(rect=(.02,.025,.99,.90),h_pad=3,w_pad=3)
    counts='   /   '.join(str(s['C_v1_raw']['detections']['frames']) for s in report['sequences'].values())
    fig.text(.055,.015,'Detections per scale:   '+counts+'      |      dyn = Dynamic-RAD ESKF',color='#bcc9da')
    fig.savefig(OUT/'v1_vs_v2_comparison.png',dpi=160)
    plt.close(fig)
    board=np.full((1050,1320,3),(39,24,16),np.uint8)
    def label(s,x,y,color=(245,235,220)):
        cv2.putText(board,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.69,color,2,cv2.LINE_AA)
    for j,s in enumerate(['Ground truth','v1 dynamic','v2 cold start','v2 quadrant init']):
        label(s,100+j*302,44)
    for row,(seq,im,m,steps,gt,tracks) in enumerate(panels):
        n=36
        y=68+row*318
        label(seq.split('_')[0],9,y+143)
        for j,v in enumerate([gt]+[tracks[c] for c in (names[1],names[4],names[5])]):
            x=100+j*302
            tile=cv2.resize(im[n],(288,288),interpolation=cv2.INTER_CUBIC)
            if np.isfinite(v[n]).all():
                # Anchor at GT position to compare attitude even for divergent ranges.
                pts=project(np.vstack([np.zeros(3),np.eye(3)*.16]),gt[n,:3],rpy_xyz_to_R(*v[n,3:]))
                pts=(pts-m[n][:2]*1050)/steps[n]*2.25+144
                pts=np.rint(pts).astype(int)
                for end,c in zip(pts[1:],[(50,60,255),(65,230,60),(255,142,32)]):
                    for col,t in [((25,25,25),5),(c,3)]:
                        cv2.arrowedLine(tile,pts[0],end,col,t,cv2.LINE_AA,tipLength=.27)
            board[y:y+288,x:x+288]=tile
    label('Frame 36   /   GT anchor     X forward: red     Y right: green     Z up: blue',100,1032)
    cv2.imwrite(str(OUT/'v2_rois_overlay.png'),board)



def tables(report):
    lines = ['# ROI-LightRAD paired ablation', '',
             'Run from the workspace root with D:/rfly/RflySim/Python38/python.exe -B -m roi_pose_exp.run_v2_ablation. Append --eval to reuse weights.',
             '', 'Each range has 116 detections and four withheld frames (58 through 61). Raw models have no gap estimates. Full yaw uses wrapped errors. C4 uses the nearest 90 degree equivalent. Flips count errors over 60 degrees. Jumps count consecutive predictions over 60 degrees apart, assigned to the later frame.',
             '', 'The e20 models use an independent 20-epoch cosine schedule matching v1. Other v2 rows use 30 epochs. Quadrant initialization retains the predicted within-quadrant angle and supplies only the nearest cardinal sector at frame zero. CPU times include preprocessing, inference, decoding and any filter step.']
    for split in ('detections', 'gap', 'all'):
        for seq, data in report['sequences'].items():
            lines += ['', '## %s / %s / %.1f px' % (split, seq, data['width_mean_px']), '',
                      '| Model | Frames | Depth m | Geo deg | Roll deg | Pitch deg | Thrust deg | Yaw deg | Flip % | C4 deg | Jumps | ms |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for name, row in data.items():
                if not name.startswith('C_'):
                    continue
                a = row[split]
                vals = [a['depth_mae_m'], a['mean_geodesic_deg'], *a['mean_abs_rpy_deg'][:2],
                        a['mean_thrust_axis_deg'], a['yaw_mae_deg'], a['yaw_flip_rate_pct'],
                        a['c4_yaw_mae_deg'], a['jumps_gt60'], a['mean_runtime_ms']]
                cells = [name, '%d/%d' % (a['available'], a['frames'])]
                cells += ['-' if v is None else str(v) if isinstance(v,int) else '%.3f' % v for v in vals]
                lines.append('| ' + ' | '.join(cells) + ' |')
    (OUT/'ablation.md').write_text('\n'.join(lines)+'\n')
