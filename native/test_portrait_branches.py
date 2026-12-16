"""Movement and replay contracts of nested hair controls."""
import unittest
from types import SimpleNamespace

import numpy as np

from auto_export import branch_warps, connect_branches
from hair_dynamics import POWER
from validate_auto import branch_bindings


class RearBranchTest(unittest.TestCase):
    def setUp(self):
        self.head=SimpleNamespace(w=1536,h=1792,unit=94.,
                                  skeleton=SimpleNamespace(start=17,grids=[None,None]))
        self.own=["C0","C1","C2","C3","C4"]
        self.inherited=["A","B","D"]
        self.params={p:([-1.,1.],0.) for p in self.own+self.inherited}
        self.params[POWER]=([0.,60.,100.],60.)
        self.lock=dict(name="BackHair04",x=480,y=122,u=0,v=0,cell=6,parent=11,
                       rgba=np.full((238,78,4),255,np.uint8),travel=1.3,flex=.7,
                       branch_of="BackHair01",own_params=self.own,
                       params=self.own+self.inherited+[POWER],
                       inherited=[(key,np.array([1.,2.]),.34) for key in self.inherited])

    def grids(self,**changes):
        parts={}
        return branch_warps(self.head,[dict(self.lock,**changes)],parts,2048,self.params)

    def test_preserves_motion_channels_and_contains_the_tip(self):
        warp=self.grids()["BackHair04"]
        self.assertEqual(warp["keys"],self.inherited+[POWER])
        self.assertEqual(warp["index"],19)
        self.assertEqual(warp["parent"],11)
        self.assertTrue(np.all((1<=warp["dims"])&(warp["dims"]<=128)))
        canvas=np.array([self.head.w,self.head.h])
        pad=self.lock["travel"]*(1+self.lock["flex"])*len(self.own)
        for point in (np.array([480,122])-pad,np.array([558,360])+pad):
            uv=(point/canvas-warp["corner"])/warp["span"]
            self.assertTrue(np.all((0<uv)&(uv<1)))

    def test_short_front_and_low_coverage_locks_keep_direct_binding(self):
        sparse=np.zeros_like(self.lock["rgba"])
        sparse[0,0]=255
        sparse[-1,-1]=255
        for update in (dict(name="FrontHair04"),dict(own_params=self.own[:3]),
                       dict(inherited=self.lock["inherited"][:1]),dict(travel=1000.),
                       dict(rgba=sparse)):
            with self.subTest(**{k:type(v).__name__ for k,v in update.items()}):
                self.assertEqual(self.grids(**update),{})

    def test_ancestor_gain_does_not_get_multiplied_by_leaf_gain(self):
        def source(xy,v):
            return xy+np.array([v["A"],2.*v["B"]]),1.
        def leaf(xy,v):
            return xy+np.array([v["C0"],-v["C1"]]),1.
        main=dict(name="BackHair01",root=[2.,1.],own_params=["A","B"],
                  params=["A","B"],deform=source,flex=.25)
        child=dict(self.lock,params=self.own,root=[6.,3.],deform=leaf)
        connect_branches([main,child])
        xy=np.array([[1.,2.],[5.,6.]])
        for power in (0.,60.,100.):
            values=dict(A=.7,B=-.34,C0=.47,C1=-.31,ParamHairPower=power)
            delta=sum(values[k]*v*(1.+power*.01*flex) for k,v,flex in child["inherited"])
            masked=dict(values,A=0,B=0)
            actual=child["deform"](xy,values)[0]
            split=child["deform"](xy,masked)[0]+delta
            np.testing.assert_allclose(actual,split,atol=1.e-8)

    def test_validates_the_parent_and_local_bindings_in_the_runtime(self):
        keys=self.inherited+[POWER]
        moc={"deformer_src.id":["Arc_BackHair01","Joint_BackHair04"],
             "deformer_src.type":[0,0],"deformer_src.local_idx":[0,1],
             "deformer_src.parent_deformer_idx":[-1,0],"deformer_src.binding_idx":[0,1],
             "warp_src.binding_idx":[0,1],"warp_src.col":[24,16],"warp_src.row":[24,32],
             "binding_src.key_table_idx_off":[0,0],"binding_src.key_table_idx_len":[0,len(keys)],
             "param_src.id":keys,"key_table_idx_src.idx":list(range(len(keys)))}
        warp={"params":keys,"cells":[16,32]}
        def check():
            return branch_bindings(moc,1,self.lock,warp,"BackHair01")
        self.assertEqual(check(),self.own+[POWER])
        for key,value in (("deformer_src.parent_deformer_idx",[-1,-1]),
                          ("warp_src.row",[24,0]),("warp_src.binding_idx",[0,0]),
                          ("key_table_idx_src.idx",[1,0,2,3])):
            old=moc[key]
            moc[key]=value
            with self.assertRaises(ValueError):
                check()
            moc[key]=old
