"""Off-line coverage tests for fingertips coinciding with a head accessory."""
from unittest import TestCase
from unittest.mock import Mock
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image

import portrait_fingertips as ft


class FingerTie(TestCase):
    def setUp(self):
        self.points=np.zeros((133,4),np.float32)
        self.points[:,2]=.82
        self.points[5:11,:2]=[(400,460),(144,480),(415,630),(145,599),(422,810),(147,462)]
        self.points[112:133,:2]=np.array([(111+i%4*19,386+(i//4)*16) for i in range(21)])
        self.size=(600,950)

    def test_optional_crops_change_with_scale_and_left_right(self):
        poses=self.points
        wrist,box,p,span=list(ft.candidates(poses,self.size))[0]
        self.assertEqual(wrist,10)
        self.assertEqual(span,80)
        self.assertEqual(box[2]-box[0],box[3]-box[1])
        np.testing.assert_allclose(p+box[:2],poses[112:133,:2])
        poses[:,0]=self.size[0]-poses[:,0]
        poses[:,:2]*=2
        mirrored=next(ft.candidates(poses,(1200,1900)))
        self.assertAlmostEqual(2*span,mirrored[-1])
        self.assertAlmostEqual((self.size[0]-box[2])*2,mirrored[1][0],delta=3)

    def test_no_trigger_for_unreliable_or_lowered_hand(self):
        self.assertFalse(list(ft.candidates(None,self.size)))
        self.assertFalse(list(ft.candidates(self.points[:17],self.size)))
        pts=self.points.copy()
        pts[112:,2]=.04
        self.assertFalse(list(ft.candidates(pts,self.size)))
        pts=self.points.copy()
        pts[112:,1]+=360
        self.assertFalse(list(ft.candidates(pts,self.size)))

    def test_preserved_hand_never_loads_editor(self):
        with TemporaryDirectory() as temporary:
            folder=Path(temporary)
            im=Image.new("RGBA",self.size,(168,148,144,255))
            im.save(folder/"underpaint.png")
            renderer=Mock()
            self.assertEqual([],ft.repair(folder,im,[dict(name="Head",role="head")],
                                          self.points,renderer,4,None,None,None))
            renderer.assert_not_called()

    def test_rejects_missing_foreground_or_a_copied_ribbon(self):
        raw=np.full((340,340,4),[194,108,165,255],np.uint8)
        a=np.zeros((340,340),np.uint8)
        a[57:109,92:175]=255
        raw[a>0]=[49,156,231,255]
        base=raw.copy()
        base[70:197,112:168]=0
        joints=np.array([[138,144],[172,215],[130,238],[103,184]])
        state=ft.analyze(raw,base,a,a,joints,100.)
        self.assertIsNone(ft.evaluate(raw,base,a,100.,state))
        self.assertIsNone(ft.evaluate(raw,raw,a,100.,state))
        new=raw.copy()
        new[a>0]=[194,108,165,255]
        verdict=ft.evaluate(raw,new,a,100.,state)
        self.assertEqual(verdict["recovered"],1)
        m=ft.analyze(raw,raw,a,a,joints,100.)
        self.assertIsNone(ft.evaluate(raw,new,a,100.,m))

    def test_other_end_of_a_ribbon_cannot_repaint_a_hidden_hat(self):
        raw=np.full((328,328,4),[158,69,143,255],np.uint8)
        base=raw.copy()
        hat=np.zeros(raw.shape[:2],np.uint8)
        hat[55:160,80:88]=255
        # A distant part of the original silhouette belongs to the cap.
        # The same pixels should be clear when the cap is taken off.
        base[52:83,90:132]=0
        base[157:182,93:139]=0
        hand=np.array([[108,206],[163,254],[142,279],[88,226]])
        state=ft.analyze(raw,base,hat,hat,hand,100.)
        self.assertFalse(state[-1][52:83].any())
        self.assertTrue(state[-1][157:182].any())
        result,cut=ft.compose(raw,base,raw,hat,100.,state)
        np.testing.assert_array_equal(result[:85],base[:85])
        self.assertEqual(result[175,116,3],255)
        self.assertEqual(cut[100,83],255)

    def test_join_two_profiles_without_a_translucent_slab(self):
        a=np.zeros((192,192,4),np.uint8)
        a[:,92:]=[125,74,96,255]
        b=a.copy()
        b[:,44:]=[150,83,117,255]
        t=np.broadcast_to(np.linspace(0.,1.,192)[:,None],a.shape[:2])
        out=ft.join_silhouettes(a,b,t,100.)
        alpha=out[:,:,3]
        self.assertLessEqual(((alpha>3)&(alpha<252)).sum(1).max(),3)
        edges=np.argmax(alpha>127,axis=1)
        self.assertLessEqual(abs(np.diff(edges)).max(),1)
        self.assertEqual(edges[[0,-1]].tolist(),[92,44])

    def test_no_matching_ink_near_the_palm(self):
        src=np.full((200,200,4),[145,30,135,255],np.uint8)
        hat=np.zeros(src.shape[:2],"uint8")
        hat[51:92,40:132]=255
        base=src.copy()
        base[100:110,71:143]=0
        paint=np.full_like(src,[51,121,42,255])
        state=ft.analyze(src,base,hat,hat,np.array([[80,112],[147,115],[142,148]]),80.)
        _,cut=ft.compose(src,base,paint,hat,80.,state)
        np.testing.assert_array_equal(cut,hat)

    def test_return_a_matching_accent_to_the_hand_only(self):
        src=np.full((340,340,4),[194,108,165,255],np.uint8)
        accessory=np.zeros(src.shape[:2],"uint8")
        accessory[51:117,89:193]=255
        accessory[121:136,144:158]=255
        src[accessory>0]=[49,156,231,255]
        bare=src.copy()
        bare[60:192,128:168]=0
        paint=src.copy()
        paint[51:117,89:193]=[194,108,165,255]
        joints=np.array([[138,144],[172,215],[130,238],[103,184]])
        state=ft.analyze(src,bare,accessory,accessory,joints,100.)
        surface,cut=ft.compose(src,bare,paint,accessory,100.,state)
        self.assertEqual(int(cut[127,151]),0)
        self.assertEqual(int(cut[81,151]),255)
        np.testing.assert_array_equal(surface[127,151],src[127,151])
        np.testing.assert_array_equal(surface[300:],bare[300:])
