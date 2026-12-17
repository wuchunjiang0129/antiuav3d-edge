import hashlib,json,unittest
from .run_experiment import images
from .evaluate import *
from .isolation import snapshot
from .quad_renderer import FILES,flight,render

class Checks(unittest.TestCase):
    def test_geometry(self):
        for d in (6,12,21):
            p,r=flight(1.3,d)
            R=rpy_xyz_to_R(*r)
            im,m,key,step=render(p,r,np.random.default_rng(1),0,20)
            uv=key*64*step+m[:2]*F
            x,Q=pnp(uv)
            np.testing.assert_allclose(x,p,atol=1e-5)
            np.testing.assert_allclose(Q,R,atol=1e-5)
            self.assertEqual(im.shape,(128,128,3))
            dt=1e-4
            a,b=[flight(1.3+s*dt,d)[0] for s in (1,-1)]
            force=(a+b-2*p)/dt**2+.12*(a-b)/(2*dt)-[0,9.81,0]
            np.testing.assert_allclose(force/np.linalg.norm(force),P_L2C@R[:,2],atol=1e-6)

    def test_split(self):
        def ids(path):
            with np.load(path) as a: return set(zip(a['clip'],a['frame']))
        train=ids(OUT/'training_ids.npz')
        test=set.union(*(ids(f) for f in OUT.glob('*_seq.npz')))
        self.assertEqual(len(train),40)
        self.assertEqual(len(test),14)
        self.assertFalse(train & test)
        def hashes(pool):
            return {hashlib.sha256(FILES[k][i].read_bytes()).digest() for k,i in pool}
        self.assertFalse(hashes(train)&hashes(test))

    @torch.no_grad()
    def test_exports(self):
        for name,cls in MODELS.items():
            net=cls().eval()
            net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True))
            graph=onnx.load(str(OUT/(name+'.onnx')))
            self.assertFalse(BAN.intersection(n.op_type for n in graph.graph.node))
            self.assertEqual(graph.opset_import[0].version,17)
            sess=ort.InferenceSession(graph.SerializeToString(),providers=['CPUExecutionProvider'])
            self.assertEqual(sess.get_inputs()[0].shape,[1,3,128,128])
            for d in (6,12,21):
                im,m,*_=next(samples(False,d))
                inp=args(name,images([im]),torch.tensor(m[None],dtype=torch.float32))
                ref=net(*inp)
                ref=list(ref) if name=='C' else [ref]
                self.assertEqual([tuple(t.shape) for t in ref],dict(A=[(1,10)],B=[(1,6,3)],C=[(1,24)]*3+[(1,2)])[name])
                pred=sess.run(None,{i.name:v.numpy() for i,v in zip(sess.get_inputs(),inp)})
                self.assertEqual(len(pred),len(ref))
                for a,b in zip(ref,pred):
                    self.assertLess(float(abs(a.numpy()-b).max()),1e-4)

    def test_isolation(self):
        before=json.loads((OUT/'before.json').read_text())
        after=snapshot()
        changed=[k for k in before.keys()|after.keys() if before.get(k)!=after.get(k)]
        save('isolation.json',dict(files_checked=len(before),changes=changed))
        self.assertEqual(changed,[])
