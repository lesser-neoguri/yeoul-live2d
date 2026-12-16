"""Checks for fitted facial channels, skin cleanup and VTS key allocation."""
import unittest

import numpy as np

from auto_export import parameter_table
from portrait_expressions import EXTRA, FITTED, FACES, REACTIONS, candidates
from portrait_face import _lip_paint, _open_smile, _expressive_lips
from portrait_studio import _key
from portrait_expressions_fit import select


class Expressions(unittest.TestCase):
    def test_face_controls_have_independent_hotkeys(self):
        self.assertEqual(len(FACES),9)
        self.assertEqual(len(EXTRA),10)
        self.assertEqual(len(FITTED),15)
        self.assertFalse(FACES.keys() & FITTED.keys())
        for count in (0,7,9):
            actions = [*FACES,*["Prop"+str(i) for i in range(count)],*EXTRA,*REACTIONS,"HairBase","HairStrong","HairExtreme","ClothStill","ClothSoft","ClothFree"]
            chords = [_key(k,k+".exp3.json",n)["Triggers"] for n,k in enumerate(actions,1)]
            chords.append(_key("Clear expressions","",0)["Triggers"])
            keys = [(c["Trigger1"],c["Trigger2"]) for c in chords]
            self.assertEqual(len(set(keys)),len(keys))
            self.assertEqual(keys[-1],("LeftControl","N0"))
            self.assertEqual(keys[9+count:19+count],[("LeftAlt","N"+str(n%10)) for n in range(1,11)])

    def test_every_variant_stays_in_range_and_keeps_a_closed_eye_closed(self):
        params = parameter_table()
        for name in ("BrowLAngle","BrowRAngle","MouthSkew","Pupil"):
            params["Param"+name] = ([-1,1],0)
        for name in ("MouthPout","EyeLight","StarEye","EyeSmile","Tear","Cheek"):
            params["Param"+name] = ([0,1],int(name=="EyeLight"))
        limits = {k:(min(a),b,max(a)) for k,(a,b) in params.items()}
        for _,values in FITTED.values():
            options = list(candidates(values,limits))
            self.assertEqual(len(options),3)
            for _,pose in options:
                for key,v in pose.items():
                    lo,_,hi = limits[key]
                    self.assertTrue(lo<=v<=hi)
                    self.assertFalse(key.startswith(("ParamShow","ParamBody","ParamAngle","ParamGesture")))
                    if key.endswith("Open") and values[key[5:]]==0:
                        self.assertEqual(v,0)

    def test_filled_mouth_and_skin_backed_line_are_distinct(self):
        skin = np.full((100,160,4),[241,211,193,255],np.uint8)
        lips = np.zeros_like(skin)
        lips[51:74,60:102] = skin[51:74,60:102]
        lips[62:64,62:100] = [85,26,29,255]
        line = _lip_paint(lips,skin)
        self.assertIsNone(_open_smile(line,(0,0,160,100)))
        lips[51:74,60:102] = [211,106,123,255]
        self.assertIs(_lip_paint(lips,skin),lips)
        values = dict(ParamMouthOpenY=.65,ParamMouthForm=.35,ParamMouthPout=0,ParamMouthSkew=0)
        xy = np.array([[62.,59.],[100.,70.]])
        for piece in _expressive_lips(lips,(0,0,160,100),{}):
            a,op = piece["deform"](xy,values)
            b,op2 = piece["deform"](xy,dict(values,ParamMouthPout=1,ParamMouthSkew=1))
            self.assertEqual(op,op2)
            np.testing.assert_allclose(b[:,0]-81,.6*(a[:,0]-81))
            np.testing.assert_allclose(b[:,1],a[:,1]-.21*(a[:,0]-81))

    def test_selection_avoids_duplicate_faces_and_breaks_ties_at_default(self):
        features = np.array([[0.,0.],[0.,0.],[.1,0.],[.8,0.],[0.,1.],[0.,1.],[0.,1.]])
        self.assertEqual(select(features,1,[[1,2,3],[4,5,6]]),[3,5])
        features[1] = np.nan
        with self.assertRaises(ValueError):
            select(features,1,[[1,2,3],[4,5,6]])
