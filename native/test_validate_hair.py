"""Synthetic face masks and projected texels. No model, images or GPU required."""
import tempfile
from pathlib import Path
import unittest

import cv2

import numpy as np

from validate_hair import CoveredLoop, crown_openings, match_openings, scalp_skin, skin_summary


class CheekMotion(unittest.TestCase):
    def test_forehead_and_tip_are_bound_before_the_yaw_sweep(self):
        from validate_hair import profile_motion
        samples=(np.arange(4)[:,None],np.ones((4,1)))
        def project(params):
            a=params["ParamAngleX"]/30
            # A taller point on one side takes over the bottom of the
            # projected silhouette. Continue tracking the neutral chin.
            skin=np.array([[.06*a,-.43],[.01*a-.07,1],[.01*a+.07,1],[.41,.81+.23*a]])
            data={"jaw":skin,"whiteL":np.array([[-.5,0]]),"whiteR":np.array([[.5,0]])}
            return {k:v@np.array([[2.,a],[-a,2.]])+[50+3*a,20] for k,v in data.items()}
        self.assertEqual(profile_motion(project,samples),dict(forehead=.12,chin=.02))
        self.assertIsNone(profile_motion(project,tuple(v[1:] for v in samples)))
        self.assertIsNone(profile_motion(lambda pose:{},samples))

    def test_translation_roll_and_zoom_cancel_but_recess_does_not(self):
        from validate_hair import cheek_probe
        yy=np.linspace(-.2,.7,31)
        jaw=np.column_stack((np.tile([-.85,.72],len(yy)),np.repeat(yy,2)))
        neutral={"jaw":jaw,"whiteL":np.array([[-.5,0]]),"whiteR":np.array([[.5,0]])}
        probes=cheek_probe(neutral,(np.arange(len(jaw))[:,None],np.ones((len(jaw),1))))
        self.assertEqual(probes(neutral)["sag"],[0.,0.])
        frame={k:q@np.array([[2.,.5],[-.5,2.]])+[57,31] for k,q in neutral.items()}
        self.assertEqual(probes(frame)["sag"],[0.,0.])
        self.assertEqual(probes(frame)["bend_deg"],[0.,0.])
        frame["jaw"][17*2+1]-=[.42,.105]
        data=probes(frame)
        self.assertEqual(data["bend_deg"][0],0.)
        self.assertGreater(data["bend_deg"][1],15.)
        self.assertEqual(data["recess"],[0.,.21])
        self.assertEqual(data["sag"],[0.,.21])
        self.assertAlmostEqual(data["margin"][1],.22)

class ScalpSkin(unittest.TestCase):
    def setUp(self):
        self.jaw = np.zeros((140, 130), np.uint8)
        self.jaw[10:130, 15:115] = 1
        self.hair = np.zeros_like(self.jaw)
        self.hair[10:66, 15:115] = 1
        y, x = np.nonzero(self.jaw)
        self.xy = np.array([x+.5, y+.5])
        self.uv = np.column_stack(((x-15)/99, (y-10)/119))

    def exposures(self):
        return scalp_skin(self.jaw, self.hair, self.xy, self.uv, 100)

    def test_open_edge_and_enclosed_island_at_rest(self):
        self.hair[10:16, 70:79] = 0
        self.hair[24:29, 32:40] = 0
        self.assertEqual([row["area_px2"] for row in self.exposures()], [54, 40])
        self.hair[10:16, 70:79] = 1  # cap covers only the upper opening
        self.assertEqual(self.exposures(), [dict(box=[32, 24, 8, 5], area_px2=40)])

    def test_high_parting_and_forehead_are_not_defects(self):
        self.hair[12:66, 50:75] = 0
        self.hair[35:37, 50:75] = 1  # sparse sampling break
        self.hair[38:48, 78:85] = 0  # detached patch near the fringe
        self.hair[13, 37] = 0
        self.assertEqual(self.exposures(), [])

    def test_temple_at_turn_follows_jaw_uv(self):
        self.hair[44:59, 15:22] = 0
        self.assertEqual(self.exposures(), [dict(box=[15, 44, 7, 15], area_px2=105)])
        # Roll the pose a quarter turn. Screen Y no longer measures face height.
        rolled = np.array([self.xy[1], self.jaw.shape[1]-self.xy[0]])
        result = scalp_skin(np.rot90(self.jaw), np.rot90(self.hair), rolled, self.uv, 100)
        self.assertEqual(result, [dict(box=[44, 108, 15, 7], area_px2=105)])

    def test_loop_requires_source_and_neutral_coverage_outside_the_face(self):
        # The right loop is already open in the drawing, the left one
        # opens only in motion. A similarly sized mark inside the face
        # must never exempt a real seam.
        raw=np.full((158,192,4),255,np.uint8)
        jaw=np.zeros(raw.shape[:2],np.uint8)
        jaw[36:133,46:146]=1
        hair=np.zeros_like(jaw)
        hair[16:96,10:178]=1
        marks=[(25,60),(162,60),(99,60)]
        for i,(x,y) in enumerate(marks):
            raw[y-8:y+8,x-4:x+4,3]=0
            if i:
                hair[y-8:y+8,x-4:x+4]=0
        neutral={"FrontHair01":np.array(marks)}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"src.png"
            cv2.imencode(".png",raw)[1].tofile(path)
            loops=crown_openings(path,neutral,100,36,jaw.shape,jaw,hair)
        self.assertEqual(len(loops),1)
        frame={"FrontHair01":neutral["FrontHair01"]+[7,-5]}
        holes=[dict(box=[x+3,y-13,8,16],area_px2=128) for x,y in marks]
        self.assertEqual(match_openings(holes,loops,frame,neutral),[holes[1]])

    def test_narrowing_diagonal_curl_and_separate_crack(self):
        shape=(156,194)
        jaw=np.zeros(shape,np.uint8)
        jaw[32:129,44:144]=1
        hair=np.zeros_like(jaw)
        hair[14:98,15:150]=1
        src=np.full((*shape,4),255,np.uint8)
        # Two slender locks lean diagonally; the outer one is narrower
        # than the full width spanned by the gap.
        for i in range(24):
            x=148+i//2
            hair[54+i,140:x+7]=1
            hair[54+i,x:x+4]=0
            src[54+i,x:x+4,3]=0
        neutral={"BackHair01":np.array([[148.,54.],[156.,76.]])}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"src.png"
            cv2.imencode(".png",src)[1].tofile(path)
            loops=crown_openings(path,neutral,100,32,shape,jaw,hair)
        self.assertEqual(len(loops),1)
        frame={"BackHair01":neutral["BackHair01"]+[4,2]}
        for shift in (0,-7):
            occupied=np.ones(shape,np.uint8)
            for i in range(4,20):
                occupied[56+i,153+i//2+shift]=0
            hole=dict(box=list(cv2.boundingRect(1-occupied)),area_px2=16)
            matched=match_openings([hole],loops,frame,neutral,occupied)
            self.assertEqual(matched,[hole] if not shift else [])

    def test_exposure_summary_scales_with_face_area(self):
        def pose(area):
            return dict(scalp_skin=[dict(area_px2=area)] if area else [])
        rest, small, large = pose(0), pose(14), pose(60)
        info = skin_summary([rest, small, large], rest, 100)
        self.assertEqual(info["scalp_skin_neutral_px2"], 0)
        self.assertEqual(info["scalp_skin_poses"], 2)
        self.assertEqual(info["scalp_skin_large_poses"], 1)
        self.assertEqual(info["scalp_skin_peak_px2"], 60)
        self.assertEqual(info["scalp_skin_peak_fraction"], .006)
        self.assertEqual(skin_summary([large], large, 200)["scalp_skin_large_poses"], 0)


class RibbonLoop(unittest.TestCase):
    def setUp(self):
        self.opaque = np.ones((170, 215), np.uint8)
        self.opaque[60:90,160:174] = 0
        self.jaw = np.zeros_like(self.opaque)
        self.jaw[33:146,42:142] = 1
        self.props = np.zeros_like(self.jaw)
        self.props[76:90,160:174] = 1
        self.drawing = np.full((*self.jaw.shape, 4), 255, np.uint8)
        self.drawing[60:76,160:174,3] = 0
        self.border = {"BackHair_A": np.array([[x, y] for x in (159.,174.)
                                              for y in range(60, 91, 3)])}

    def register(self):
        covered = CoveredLoop(self.opaque, self.props, 100)
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/"art.png"
            cv2.imencode(".png", self.drawing)[1].tofile(file)
            return crown_openings(file, self.border, 100, 33, self.jaw.shape,
                                  self.jaw, self.opaque, covered)

    def test_explained_by_deployed_ribbon(self):
        loops = self.register()
        self.assertIsNotNone(loops[0][4])
        turn = cv2.getRotationMatrix2D((167.,75.), -18, 1.05)
        turn[:,2] += [4, 6]
        frame = {n:x @ turn[:,:2].T + turn[:,2] for n,x in self.border.items()}
        occ = cv2.warpAffine(self.opaque, turn, self.opaque.shape[::-1],
                             flags=cv2.INTER_NEAREST, borderValue=1)
        hole = dict(box=list(cv2.boundingRect(1-occ)), area_px2=int(np.count_nonzero(1-occ)))
        self.assertEqual(match_openings([hole], loops, frame, self.border, occ), [hole])
        # Identical shape and area, displaced against its moving border.
        shifted = np.roll(occ, 4, axis=1)
        flaw = dict(box=list(cv2.boundingRect(1-shifted)), area_px2=hole["area_px2"])
        self.assertEqual(match_openings([flaw], loops, frame, self.border, shifted), [])

    def test_reject_new_branch_and_collateral_crack(self):
        loops = self.register()
        occupied = self.opaque.copy()
        occupied[66:70,174:186] = 0
        flaw = dict(box=[160,60,26,30],area_px2=468)
        self.assertEqual(match_openings([flaw], loops, self.border, self.border, occupied), [])
        # One matching source loop cannot cover two holes.
        occupied = self.opaque.copy()
        occupied[70:95,178:188] = 0
        ok = dict(box=[160,60,14,30],area_px2=420)
        nearby = dict(box=[178,70,10,25],area_px2=250)
        self.assertEqual(match_openings([nearby,ok], loops, self.border, self.border, occupied), [ok])

    def test_requires_accessory_mesh_and_clear_source(self):
        self.props[:] = 0
        self.assertIsNone(self.register()[0][4])
        self.props[76:90,160:174] = 1
        self.drawing[:,:,3] = 255
        self.assertFalse(self.register())

    def test_reject_one_sided_or_sparse_controls(self):
        self.border["BackHair_A"] = self.border["BackHair_A"][:10]
        self.assertIsNone(self.register()[0][4])
        self.border["BackHair_A"] = self.border["BackHair_A"][:2]
        self.assertIsNone(self.register()[0][4])
