import unittest, sys, os, json
from . import ROOT, OUT
from .run_v3_experiment import load, BAN, inputs, samples
from .models_v3 import harmonic_loss
import torch
import numpy as np
import onnx
import onnxruntime as ort

class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net = load('C_v3')
        cls.graph = onnx.load(str(OUT/'C_v3.onnx'))
        cls.report = json.loads((OUT/'v3_metrics.json').read_text())

    def test_contract(self):
        onnx.checker.check_model(self.graph)
        self.assertEqual(self.graph.opset_import[0].version,17)
        def signature(xs):
            return [(x.name,x.type.tensor_type.elem_type,[d.dim_value for d in
                    x.type.tensor_type.shape.dim]) for x in xs]
        g = self.graph.graph
        self.assertEqual(signature(g.input),[('roi',1,[1,3,128,128]),('metadata',1,[1,5])])
        self.assertEqual(signature(g.output),[(k,1,[1,24]) for k in
                         ('roll_24','pitch_24','yaw_24')]+[('delta_logsigma',1,[1,2])])
        self.assertFalse(BAN.intersection(n.op_type for n in g.node))
        self.assertLessEqual(sum(p.numel() for p in self.net.parameters()),1200000)
        self.assertLessEqual(self.report['audit']['macs'],80000000)

    def test_static_coords(self):
        coords = dict(self.net.named_buffers())['coords']
        self.assertEqual(tuple(coords.shape),(1,2,4,4))
        self.assertFalse(coords.requires_grad)
        self.assertTrue(torch.equal(coords[0,0,0],torch.linspace(-1,1,4)))
        self.assertTrue(torch.equal(coords[0,1,:,0],torch.linspace(-1,1,4)))
        g = self.graph.graph
        self.assertIn('coords',{t.name for t in g.initializer})
        self.assertTrue(any(n.op_type=='Concat' and 'coords' in n.input for n in g.node))

    @torch.no_grad()
    def test_parity(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        sess = ort.InferenceSession(self.graph.SerializeToString(),options,providers=['CPUExecutionProvider'])
        for d in (6,12,21):
            im,m,*_ = next(samples(False,False,d))
            x,meta = inputs([im],[m])
            y = sess.run(None,dict(roi=x.numpy(),metadata=meta.numpy()))
            for a,b in zip(self.net(x,meta),y,strict=True):
                self.assertLess(float(abs(a.numpy()-b).max()),1e-4)

    def test_c4(self):
        a = torch.randn(8,24,requires_grad=True)
        y = torch.randn(8)
        loss = harmonic_loss(a,y)
        torch.testing.assert_close(loss,harmonic_loss(a,y+torch.pi/2))
        loss.backward()
        self.assertGreater(float(a.grad[:,:12].abs().sum()),0)

    def test_coverage(self):
        for seq in self.report['sequences'].values():
            for mode in ('raw','dyn','dyn_qinit'):
                item = seq['C_v3_'+mode]
                self.assertEqual(item['detections']['available'],116)
                self.assertEqual(item['gap']['available'],0 if mode=='raw' else 4)
        with np.load(OUT/'teacher.npz') as d:
            self.assertEqual(d['roi'].shape,(30,128,128,3))
            for key in ('roll_24','pitch_24','yaw_24','depth','z_delta','log_sigma_depth'):
                self.assertTrue(np.isfinite(d[key]).all())

    def test_write_boundary(self):
        # Synthetic audit events never open files, including if the guard regresses.
        for sub in ('dynamic_rad','roi_pose_exp','deploy_rk3588','scripts','configs','upstream'):
            with self.assertRaises(PermissionError):
                sys.audit('open',str(ROOT/sub/'probe'),'w',os.O_WRONLY)
        for name in ('roi_pose_exp.train_v2','roi_pose_exp.run_experiment','dynamic_rad.eval_benchmark'):
            self.assertNotIn(name,sys.modules)

    def test_read_only_sources(self):
        # Compare the scoped source inventory captured at verification time.
        for name,stamp in json.loads((OUT/'sources.json').read_text()).items():
            stat = (ROOT/name).stat()
            self.assertEqual([stat.st_size,stat.st_mtime_ns],stamp,name)
