"""The accessory classifier must not steal facial paint or animate zippers."""
import unittest
import cv2
import numpy as np
from PIL import Image

import portrait_marker as marker
from portrait_echo import duplicate


class MarkerTests(unittest.TestCase):
    def setUp(self):
        self.labels=np.zeros((400,400),np.uint8)
        self.change=30+self.labels
        self.raw=np.zeros((400,400,4),np.uint8)
        self.raw[:]=[180,148,174,255]
        self.lr=np.array([[170.,228.],[230.,228.]])
        self.marks=np.zeros((28,3))
        self.marks[24:]=[[184,279,.96],[201,276,.91],[218,277,.93],[199,284,.87]]
        self.face=self.lr,self.marks
        self.labels[277:282,189:210]=1
        self.labels[197:217,94:114]=1
        self.labels[197:217,285:305]=1

    def test_protect_lip_and_keep_side_markers(self):
        result=marker.veto_features(self.labels,self.change,self.face)
        self.assertEqual(result,dict(mouth=105))
        self.assertEqual(self.labels.sum(),800)
        self.assertEqual(self.labels[207,103],1)

    def test_keep_crossing_hand_and_low_confidence_features(self):
        self.labels[280:345,192:203]=1
        before=self.labels.copy()
        self.assertFalse(marker.veto_features(self.labels,self.change,self.face))
        np.testing.assert_array_equal(self.labels,before)
        self.labels[282:]=0
        self.change[:]=109
        self.assertFalse(marker.veto_features(self.labels,self.change,self.face))
        self.marks[:,2]=.36
        self.assertFalse(marker.veto_features(self.labels,self.change*0,self.face))

    def test_link_both_sides_only_when_evidence_agrees(self):
        mask=np.zeros_like(self.labels)
        cv2.ellipse(mask,(200,201),(97,133),0,180,360,1,12)
        mask[193:218,94:114]=1
        mask[193:218,285:305]=1
        self.change[:]=mask*149
        self.raw[mask>0,:3]=[40,46,57]
        def segment(art,pts,flags):
            results=np.broadcast_to(mask.astype("float32")-.5,(len(pts),1,400,400))
            return results,np.full((len(pts),1),.89)
        args=self.labels,self.raw,self.raw[:,:,:3],self.change,self.face,segment
        result=marker.recover_band(*args)
        self.assertIsNotNone(result)
        linked,note=result
        self.assertGreater(note["agreement"],.90)
        self.assertGreater(np.sum((linked>0)&(mask>0)),mask.sum()*.95)
        self.labels[:,265:]=0
        self.assertIsNone(marker.recover_band(*args))

    def test_regular_teeth_stay_on_garment(self):
        group=[]
        for i in range(8):
            cut=np.zeros_like(self.labels)
            cut[40+i*9:46+i*9,205-i:211-i]=1
            group.append(("wear",cut))
        group.extend([("head",group[0][1]),("held",group[2][1])])
        rest,n=marker.preserve_trim(group,400)
        self.assertEqual(n,8)
        self.assertEqual([role for role,_ in rest],["head","held"])

    def test_a_charm_and_sparse_buttons_are_not_trim(self):
        group=[]
        for i in range(5):
            cut=np.zeros_like(self.labels)
            cut[40+i*24:45+i*24,205:211]=1
            group.append(("wear",cut))
        self.assertEqual(marker.preserve_trim(group,400)[1],0)

    def test_copy_below_seam_rejected_only_for_matching_motif(self):
        im=self.raw.copy()
        im[:]=[236,231,215,255]
        for y in (146,201):
            im[y:y+52,142:193,:3]=[45,26,48]
            im[y+11:y+41,162:174,:3]=202
        def test():
            return duplicate(Image.fromarray(im),dict(original_box=[0,0,400,200]),202.)
        self.assertIsNotNone(test())
        im[201:253,142:193,:3]=[45,26,48]
        self.assertIsNone(test())
        # Repeating solid buttons and normal seams are valid.
        im[:,59:65,:3]=11
        self.assertIsNone(test())
