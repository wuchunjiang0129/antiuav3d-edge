import unittest
from .run_v2_ablation import (V, OUT, load, images, samples, decode_v2, BAN, quadrant,
                              torch, np, onnx, ort, json, ROILightRAD)
from .train_v2 import inventory
from .models_v2 import ROILightRADv2, yaw_loss, thrust_loss, loss_v2


class Checks(unittest.TestCase):
    def test_isolation(self):
        before = json.loads((V/'before.json').read_text())
        after = inventory()
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        (V/'isolation.json').write_text(json.dumps(dict(files_checked=len(before), changes=changed)))
        self.assertEqual(changed, [])

    def test_architecture_and_loss(self):
        net = ROILightRADv2()
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(count(net.gate), 161)
        self.assertEqual(count(net)-count(ROILightRAD()), 1536)
        self.assertTrue(all(a[0].in_features == 164 for a in net.angles))
        a = torch.zeros(1,24,requires_grad=True)
        yaw_loss(a, torch.tensor([11]), torch.tensor([.2])).backward()
        w = torch.zeros(12)
        w[[11,2,5,8]] = torch.tensor([.64,.12,.12,.12])
        torch.testing.assert_close(a.grad[0,:12], 1/12-w)
        torch.testing.assert_close(a.grad[0,12:], -.2*w)
        b = torch.zeros(1,24)
        b[0,11] = 100
        c = torch.zeros_like(b)
        c[0,0] = 100
        R = torch.eye(3)[None]
        R[0,:,2] = torch.tensor([0.,.5,3**.5/2])
        self.assertLess(abs(thrust_loss(b,c,R).item()), 1e-6)
        loss = loss_v2(net, torch.randn(2,3,128,128), torch.ones(2,5),
                       torch.zeros(2,3), torch.eye(3).repeat(2,1,1), torch.ones(2))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    @torch.no_grad()
    def test_export_and_depth(self):
        torch.set_num_threads(1)
        net = load(V/'C_v2.pt')
        graph = onnx.load(str(V/'C_v2.onnx'))
        onnx.checker.check_model(graph)
        self.assertEqual(graph.opset_import[0].version,17)
        self.assertFalse(BAN.intersection(n.op_type for n in graph.graph.node))
        sess = ort.InferenceSession(graph.SerializeToString(),providers=['CPUExecutionProvider'])
        self.assertEqual([i.shape for i in sess.get_inputs()], [[1,3,128,128],[1,5]])
        self.assertLess(json.loads((V/'v2_metrics.json').read_text())['audit']['gmac'],.035)
        worst = 0.
        for d in (6,12,21):
            for im,m,*_, in samples(False,d):
                x,t = images([im]), torch.tensor(m[None],dtype=torch.float32)
                ref = net(x,t)
                out = sess.run(None,dict(roi=x.numpy(),metadata=t.numpy()))
                self.assertEqual(len(out),4)
                for a,b in zip(ref,out):
                    self.assertEqual(tuple(a.shape),b.shape)
                    worst = max(worst,float(abs(a.numpy()-b).max()))
                _,obs = decode_v2(ref,m)
                self.assertEqual(obs.depth_z,m[4]+float(ref[-1][0,0]))
                self.assertEqual(obs.log_sigma_depth,float(ref[-1][0,1]))
                self.assertEqual((obs.lwh,obs.box_wh_px,obs.z_geo),(None,None,None))
        print('360 ROI max abs',worst)
        self.assertLess(worst,1e-4)
        (V/'parity.json').write_text(json.dumps(dict(rois=360,max_abs=worst)))

    def test_replay(self):
        for seq in ('near_seq','mid_seq','far_seq'):
            with np.load(V/(seq+'.npz')) as new, np.load(OUT/(seq+'.npz')) as old:
                for key in ('gt','meta','clip','frame','gap','C_raw','C_dyn'):
                    np.testing.assert_array_equal(old[key],new[key.replace('C_', 'C_v1_')])
                self.assertEqual(new['gap'].sum(),4)
                for name in new.files:
                    if name.startswith('C_'):
                        self.assertEqual(np.isfinite(new[name]).all(1).sum(),116 if name.endswith('raw') else 120)
                    if name.endswith('qinit'):
                        self.assertEqual(quadrant(new[name][0,5]),quadrant(new['gt'][0,5]))
