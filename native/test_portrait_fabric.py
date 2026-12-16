"""Independent garment motion and constrained mesh tests."""
from types import SimpleNamespace
from itertools import product
import unittest

import numpy as np

from portrait_fabric import panel,bodice,sleeve,bounded_modes,_chain,contact_order
from auto_export import parameter_table,pendulum
from validate_hair import Pendulum
import hair_dynamics


class Fabric(unittest.TestCase):
    def test_seated_wedge_uses_shirt_evidence_and_respects_real_cuff(self):
        from portrait_fabric import seat_sleeve
        arm=dict(wrist=(60,105),shoulder=(66,9),grip=(106,93))
        y,x=np.ogrid[:135,:134]
        a=np.zeros((135,134,4),np.uint8)
        a[42:66,55:66]=[145,146,171,255]
        a[90:107,45:115]=[240,189,190,255]
        coat=np.full_like(a,255)
        for hidden in (True,False):
            sleeve=np.zeros_like(a)
            sleeve[35:49,55:66]=a[42,55]
            hand=dict(x=0,y=0,rgba=a.copy())
            ref=coat.copy() if hidden else a.copy()
            ref[42:46]=a[42:46]
            ref[90:107]=a[90:107]
            split=seat_sleeve(arm,hand,dict(x=0,y=0,rgba=sleeve),coat,ref,x,y,46)
            self.assertEqual(bool(split),hidden)
            np.testing.assert_array_equal(hand["rgba"][90:],a[90:])
            if hidden:
                np.testing.assert_array_equal(sleeve[42:66,55:66],a[42:66,55:66])
                self.assertFalse(hand["rgba"][42:66,55:66,3].any())
            else:
                np.testing.assert_array_equal(hand["rgba"],a)

    def test_wire_moves_between_endpoints_and_hand(self):
        from portrait_fabric import cord_field
        def body(x,y):
            return ((x*0.,y*0.),(x*0.,y*0.))
        fn=cord_field(dict(y=24,rgba=np.zeros((380,40,4))),body,40.,[(32.,205.)])
        p=np.array([24.,133.,205.,300.,404.])
        (x,_),(z,_)=fn(np.full_like(p,32.),p)
        for signal in (x,z):
            np.testing.assert_allclose(signal[[0,2,4]],0.,atol=1e-7)
            self.assertTrue((signal[[1,3]]>.15).all())

    def setUp(self):
        self.s=SimpleNamespace(waist=230,hip=275,ankle=550,neck=90,center=140,
                               rib_center=140,unit=40,shoulder_span=125,planted=True,cropped=False)

    def contact_case(self,side="R",*,behind=False,continuous=False,palm_only=False,raised=False):
        # An off-centre arm overlaps the coat at two unrelated depths.
        shirt=np.zeros((160,120,4),np.uint8)
        shirt[96:154,42:64]=[40,60,68,255]
        if not palm_only:
            shirt[22:58,42:64]=[40,60,68,255]
        if continuous:
            shirt[53:99,42:64]=[40,60,68,255]
        arm=np.zeros((122,32,4),np.uint8)
        arm[:,2:30]=[240,185,164,255]
        arm[:,1]=[205,113,145,96]
        ref=shirt.copy()
        if not behind:
            ref[96:142,42:64]=[235,180,166,255]
        rig=SimpleNamespace(s=self.s,fabric={},arms={
            side:dict(contact=[58,122],elbow=[53,58],wrist=[53,106],raised=raised)})
        hand=dict(name="handwear-"+("l" if side=="R" else "r"),x=38,y=20,rgba=arm.copy(),
                  params=[],parent=7,body_grid="Arm"+side)
        pieces=[hand,dict(name="topwear"),dict(name="topwearVolume"),dict(name="neckwear")]
        contact_order(rig,{"topwear":shirt},pieces,ref)
        return rig,pieces,arm

    def test_pocket_hand_crosses_coat_without_lifting_shoulder(self):
        for side in ("L","R"):
            rig,pieces,original=self.contact_case(side)
            self.assertEqual(rig.fabric["front_hands"],[side])
            hand,_,_,palm,neck=pieces
            self.assertEqual(palm["name"],"ContactHand"+side)
            self.assertEqual(neck["name"],"neckwear")
            self.assertEqual(palm["parent"],hand["parent"])
            self.assertEqual(palm["body_grid"],hand["body_grid"])
            a=hand["rgba"][:,:,3]
            b=np.zeros_like(a)
            y,x=palm["y"]-hand["y"],palm["x"]-hand["x"]
            h,w=palm["rgba"].shape[:2]
            b[y:y+h,x:x+w]=palm["rgba"][:,:,3]
            self.assertEqual(a[96,10],0)
            self.assertEqual(b[12,10],0)
            self.assertFalse(((a>0)&(b>0)&(a<255)).any())
            np.testing.assert_array_equal(np.maximum(a,b),original[:,:,3])

    def test_registered_hand_keeps_original_order_when_ambiguous(self):
        for setting in (dict(behind=True),dict(continuous=True),dict(raised=True)):
            rig,pieces,original=self.contact_case(**setting)
            self.assertNotIn("front_hands",rig.fabric)
            self.assertEqual(len(pieces),4)
            np.testing.assert_array_equal(pieces[0]["rgba"],original)

    def test_split_sleeve_keeps_contacting_hand_in_front_of_shirt(self):
        for side,tag in (("L","r"),("R","l")):
            coat=np.full((150,120,4),[30,35,78,255],np.uint8)
            arm=np.full((60,32,4),[245,180,123,255],np.uint8)
            ref=coat.copy()
            ref[80:140,30:62]=arm
            rig=SimpleNamespace(s=self.s,fabric={},arms={
                side:dict(grip=[47,120],elbow=[47,60],wrist=[47,106],
                          shoulder=[47,20],raised=True)})
            hand=dict(name="handwear-"+tag,x=30,y=80,rgba=arm.copy(),
                      params=["ParamGesture"+side],parent=7,body_grid="Arm"+side)
            pieces=[dict(name="ClothSleeve"+side,x=30,y=80,rgba=np.zeros_like(arm)),
                    hand,dict(name="topwear"),
                    dict(name="topwearVolume"),dict(name="neckwear")]
            contact_order(rig,{"topwear":coat},pieces,ref)
            self.assertEqual(rig.fabric["front_hands"],[side])
            self.assertIs(pieces[3],hand)
            np.testing.assert_array_equal(hand["rgba"],arm)

    def test_grip_validator_uses_the_animated_contact_mesh(self):
        from validate_auto import grips
        tri=np.array([[0,1,2]])
        model=SimpleNamespace(origin=(0,0),ppu=SimpleNamespace(value=1),idx=[tri]*3)
        stance={"arms":{"R":{"contact":[1,1]}}}
        xy=np.array([[0.,0.],[3.,0.],[0.,-3.]])
        names={"handwear-l":0,"bottomwear":1}
        base=list(grips(model,names,[xy,xy],stance))[0]
        self.assertEqual([item[0] for item in base],[0,1])
        names["ContactHandR"]=2
        split=list(grips(model,names,[xy+10,xy,xy],stance))[0]
        self.assertEqual([item[0] for item in split],[2,1])
        with self.assertRaisesRegex(ValueError,"ContactHandR"):
            list(grips(model,names,[xy,xy,xy+10],stance))

    def test_palm_only_reorders_without_copying(self):
        rig,pieces,original=self.contact_case(palm_only=True)
        self.assertEqual(len(pieces),4)
        self.assertEqual(pieces[2]["name"],"handwear-l")
        np.testing.assert_array_equal(pieces[2]["rgba"],original)

    def test_waist_and_contact_stay_pinned(self):
        x=np.array([120,190,130,130,140])
        y=np.array([230,395,370,550,90])
        a,b=panel(self.s,[(190,395)],410)(x,y)
        for vx,vy in (a,b):
            np.testing.assert_allclose([vx[[0,1,3,4]],vy[[0,1,3,4]]],0.)
            self.assertGreater(vx[2],1.)
        for vx,vy in bodice(self.s,None,440,[(190,395)])(x,y):
            np.testing.assert_allclose([vx[[0,1,3,4]],vy[[0,1,3,4]]],0.)

    def test_skin_and_grip_are_not_sleeve_pixels(self):
        raw=np.zeros((210,52,4),np.uint8)
        raw[5:200,5:45]=[30,58,99,255]
        raw[175:200,5:45]=[220,190,178,255]
        arm=dict(shoulder=[25.,20.],elbow=[25.,80.],wrist=[25.,128.],contact=[25.,180.])
        skin=np.array([220.,190.,178.])
        piece=dict(x=0,y=0,rgba=raw.copy())
        cloth,field=sleeve(piece,arm,"L",40,skin)
        self.assertEqual(cloth["rgba"][180,25,3],0)
        self.assertEqual(piece["rgba"][180,25,3],255)
        self.assertEqual(cloth["rgba"][82,25,3],255)
        np.testing.assert_array_equal(np.maximum(piece["rgba"][:,:,3],cloth["rgba"][:,:,3]),raw[:,:,3])
        for dx,dy in field(np.array([25,25,25]),np.array([20,80,180])):
            self.assertEqual(dx[0],0.)
            self.assertGreater(dx[1],0.)
            self.assertEqual(dx[2],0.)
        raw[5:200,5:45]=[220,190,178,255]
        self.assertIsNone(sleeve(dict(x=0,y=0,rgba=raw),arm,"L",40,skin))

    def test_interpolated_extremes_preserve_orientation(self):
        mesh=SimpleNamespace(verts=np.array([[0.,0.],[2.,0.],[0.,3.]]),indices=np.arange(3))
        modes,limit=bounded_modes(mesh,[np.array([[0.,0.],[-8.,1.],[0.,1.]]),
                                       np.array([[0.,0.],[0.,1.],[1.,-4.]])])
        self.assertLess(limit,1.)
        for u,v in product(np.linspace(-1,1,7),repeat=2):
            p=mesh.verts+u*modes[0]+v*modes[1]
            self.assertGreater(np.linalg.det(p[1:]-p[:1]),0.)

    def test_body_only_drives_fabric_and_hair(self):
        params=parameter_table()
        chains=[]
        keys=_chain("Panel",5.,params,chains,pendulum)
        limits={k:(v[0],a,v[-1]) for k,(v,a) in params.items()}
        hair=hair_dynamics.chain(True,4.)
        chains=[Pendulum(g,limits) for g in (chains[0][1],hair)]
        values=[]
        for tick in range(240):
            v={"ParamBodySway":.62 if 8<tick<35 else 0.}
            for chain in chains:
                chain.step(v)
            values.append([v[k] for k in [*keys,*hair_dynamics.CHANNELS[True]]])
        signals=np.asarray(values)
        self.assertTrue((abs(signals).max(0)>.01).all())
        self.assertLess(abs(signals[-1]).max(),.01)
        self.assertFalse(np.allclose(signals[:,0],signals[:,1]))
