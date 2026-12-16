"""Checks for tilted faces, raised hands and their carried objects."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from auto_export import (BODY_LAYERS, Portrait, portrait_pose, reject_false_veil,
                         recover_coverage, clear_fringe_on_nose)
from portrait_face import _open_smile


def ellipse(x,y,w,h):
    image=np.zeros((360,360,4),np.uint8)
    cv2.ellipse(image,(x,y),(w,h),0,0,360,(195,82,94,255),-1)
    return image


class PosedPortrait(unittest.TestCase):
    def test_partial_sclera_preserves_both_irises_and_lashes(self):
        eyes=np.array([[112.,146.],[248.,162.]])
        fit=SimpleNamespace(eyes=eyes,widths=[52.,55.],face_ok=True)
        for source in (0,1):
            art={}
            for side,xy in zip("rl",eyes.astype(int)):
                art["irides-"+side]=ellipse(*xy,12,12)
                art["eyelash-"+side]=ellipse(*xy,28,15)
            original=art.copy()
            art["eyewhite"]=ellipse(*eyes[source].astype(int),25,16)
            portrait_pose.recover_sclera(art,fit)
            self.assertNotIn("eyewhite",art)
            for key,layer in original.items():
                self.assertIs(layer,art[key])
            for side in "rl":
                iris=art["irides-"+side][:,:,3]>100
                self.assertGreater((art["eyewhite-"+side][:,:,3][iris]>96).mean(),.98)

    def test_unconfirmed_or_closed_eye_is_not_mirrored(self):
        layers=self.single_eye()
        fit=SimpleNamespace(eyes=np.array([[112.,146.],[248.,162.]]),widths=[52.,55.],face_ok=True)
        portrait_pose.recover_sclera(layers,fit)
        self.assertIn("eyewhite",layers)
        layers["irides-r"]=layers.pop("irides")
        layers["irides-l"]=ellipse(248,162,12,1)
        portrait_pose.recover_sclera(layers,fit)
        self.assertNotIn("eyewhite-l",layers)

    def single_eye(self,mirror=False):
        layers={"face":ellipse(180,165,145,144),
                "eyelash-r":ellipse(112,146,38,12),"eyelash-l":ellipse(248,162,45,5),
                "eyebrow-r":ellipse(112,99,32,4),"eyebrow-l":ellipse(248,115,32,4),
                "eyewhite":ellipse(116,152,28,19),"irides":ellipse(122,152,13,16)}
        if mirror:
            def swap(k):
                return k[:-1]+("l" if k[-1]=="r" else "r") if "-" in k else k
            return {swap(k):a[:,::-1].copy() for k,a in layers.items()}
        return layers

    def test_wink_preserves_painted_lash_roll_and_direction_of_gaze(self):
        def center(image):
            y,x=np.nonzero(image[:,:,3]>96)
            return np.array([x.mean(),y.mean()])
        for mirror in (False,True):
            layers=self.single_eye(mirror)
            visible,closed="lr" if mirror else "rl"
            painted=layers["eyelash-"+closed]
            iris=layers["irides"]
            portrait_pose.recover_wink(layers)
            self.assertIs(layers["wink-"+closed],painted)
            self.assertIs(layers["irides-"+visible],iris)
            eye=center(layers["eyewhite-"+closed])
            self.assertAlmostEqual(eye[1],168,delta=2)
            gaze=center(layers["irides-"+closed])-eye
            self.assertGreater((-1 if mirror else 1)*gaze[0],2)
            portrait_pose.recover_wink(layers)
            self.assertIs(layers["wink-"+closed],painted)

    def test_wink_rejects_ambiguous_input_without_altering_the_split(self):
        for issue in ("double","missing","mixed"):
            layers=self.single_eye()
            if issue=="double":
                layers["eyewhite"]=ellipse(180,146,102,15)
            elif issue=="missing":
                del layers["eyelash-l"]
            else:
                layers["irides-r"]=layers["irides"]
            before=set(layers)
            portrait_pose.recover_wink(layers)
            self.assertEqual(set(layers),before)

    def test_cheek_touch_discards_only_unseen_duplicate_hair(self):
        fringe=ellipse(80,165,38,120)
        cv2.line(fringe,(104,160),(159,160),(185,145,118,255),6)
        cv2.line(fringe,(104,125),(159,125),(185,145,118,255),6)
        hand=ellipse(146,160,30,10)
        visible=hand[:,:,3]>0
        face=ellipse(180,165,70,100)[:,:,3]>0
        original=fringe.copy()
        self.assertEqual(portrait_pose.clear_duplicate_tip(fringe,hand,face,visible,original,100),0)
        np.testing.assert_array_equal(fringe,original)
        self.assertEqual(portrait_pose.clear_duplicate_tip(fringe,hand,face,visible,hand,100),1)
        self.assertEqual(fringe[160,150,3],0)
        self.assertEqual(fringe[125,150,3],255)

    def test_pin_restores_all_petals_from_partial_seed(self):
        hair=ellipse(180,165,140,140)
        hair[hair[:,:,3]>0,:3]=[180,159,137]
        art=hair.copy()
        cv2.circle(art,(180,160),24,(186,80,72,255),-1)
        part=np.zeros_like(hair)
        part[156:202,155:198]=art[156:202,155:198]
        self.assertTrue(portrait_pose.refine_pin(part,art,hair,144))
        np.testing.assert_array_equal(part[144,180],art[144,180])
        np.testing.assert_array_equal(hair[144,180],[180,159,137,255])
        self.assertEqual(part[200,170,3],0)

    def test_an_unrelated_hole_cannot_hide_behind_a_tracked_hair_loop(self):
        from validate_hair import match_openings
        loop=(np.array([80,60]),100,{"lock":np.array([0,1])})
        frame={"lock":np.array([[108,64],[100,66]])}
        neutral={"lock":frame["lock"]-[24,5]}
        known=dict(box=[99,60,10,10],area_px2=100)
        defects=[dict(box=[55,55,10,10],area_px2=100),dict(box=[95,56,18,18],area_px2=280)]
        self.assertEqual(match_openings(defects+[known],[loop],frame,neutral),[known])

    def test_occluded_thighs_are_behind_the_hem(self):
        self.assertLess(BODY_LAYERS.index("legwear"),BODY_LAYERS.index("bottomwear"))
        self.assertLess(BODY_LAYERS.index("legwear"),BODY_LAYERS.index("footwear"))

    def test_restore_visible_skin_in_an_open_shoe(self):
        ref=np.zeros((200,140,4),np.uint8)
        ref[113:175,45:93]=[220,145,132,255]
        ref[136:141,57:59]=0  # A genuine gap in the drawing.
        shoe=ref.copy()
        shoe[126:152,52:83]=0
        layers={"legwear":np.zeros_like(ref),"footwear":shoe}
        recover_coverage(layers,ref)
        np.testing.assert_array_equal(layers["legwear"][132,69],ref[132,69])
        self.assertEqual(layers["legwear"][138,58,3],0)
        self.assertEqual(layers["legwear"][113,65,3],0)
        self.assertEqual(layers["footwear"][132,69,3],0)

    def test_hair_overlaps_detachable_accessory_only_at_lost_foreground(self):
        hair=np.zeros((200,150,4),np.uint8)
        hair[:180,40:115]=[170,132,155,255]
        bare=hair[:,:,3].copy()
        hat=np.zeros_like(bare)
        hat[10:132,10:35]=255
        dressed=bare.copy()
        dressed[10:132,10:40]=255
        dressed[70:89,35:40]=0
        portrait_pose.support_hair({"back hair":hair},dressed,bare,hat,65,110)
        self.assertEqual(hair[33,33,3],255)
        self.assertEqual(hair[80,38,3],0)
        self.assertEqual(hair[115,33,3],0)
        self.assertEqual(hair[50,10,3],0)

    def test_keep_visible_palm_and_underpaint_beneath_a_plate(self):
        hand=ellipse(210,180,41,74)
        plate=ellipse(180,100,95,40)[:,:,3]
        bare=hand.copy()
        dressed=bare.copy()
        dressed[123:162,200:211]=[235,155,135,255]
        dressed[296:300,170:180]=[240,170,180,255]
        portrait_pose.restore_grip(hand,plate,dressed,bare,54)
        np.testing.assert_array_equal(hand[127,207],bare[127,207])
        np.testing.assert_array_equal(hand[155,207],dressed[155,207])
        self.assertEqual(hand[297,175,3],0)

    def test_redrawn_fingers_do_not_change_visible_skin(self):
        hand=np.zeros((300,260,4),np.uint8)
        hand[143:195,110:155]=[221,153,133,255]
        prop=np.zeros(hand.shape[:2],bool)
        prop[65:145,60:200]=True
        clean=np.zeros_like(hand)
        clean[123:182,113:151]=[227,168,154,255]
        contact=(hand[:,:,3]>0)&~prop
        before=hand.copy()
        portrait_pose.hidden_fingers(hand,prop,contact,before,clean,61)
        self.assertTrue((hand[:143,:,3]>0).any())
        np.testing.assert_array_equal(hand[~prop],before[~prop])
        grip=np.zeros_like(hand)
        grip[prop]=[212,191,159,255]
        hand=before.copy()
        portrait_pose.hidden_fingers(hand,prop,contact,before,clean,61,grip)
        self.assertGreater(np.count_nonzero(grip[~prop,3]),0)
        np.testing.assert_array_equal(hand[~prop],before[~prop])
        self.assertFalse(grip[151:,:,3].any())
        shown=np.where(grip[:,:,3:4]>0,grip,hand)
        np.testing.assert_array_equal(shown[~prop],before[~prop])

    def test_missing_band_does_not_recolour_the_twin_tails(self):
        # This spurious upside-down U covers no facial landmark. Both
        # hair plates carry better evidence, including the highlighted edge.
        ink=np.zeros((80,90,4),np.uint8)
        ink[:]=[155,119,140,255]
        ink[:,14:18]=[211,176,199,255]
        fringe=ink.copy()
        fringe[36:]=0
        band=np.zeros_like(ink)
        band[12:62,13:25]=[115,109,78,255]
        band[12:62,66:75]=[115,109,78,255]
        band[10:19,22:68]=[115,109,78,255]
        art={"front hair":fringe,"back hair":ink,"headwear":band,
             "face":np.zeros_like(ink)}
        self.assertEqual(reject_false_veil(art,ink),["headwear"])
        art["headwear"]=band
        dressed=ink.copy()
        dressed[band[:,:,3]>0]=band[band[:,:,3]>0]
        self.assertFalse(reject_false_veil(art,dressed))
        # An unsupported gap in the hair cannot justify dropping the band.
        sparse=ink.copy()
        sparse[19:62,:25]=0
        art["back hair"]=sparse
        self.assertFalse(reject_false_veil(art,ink))

    def test_source_evidence_for_headwear(self):
        ref=ellipse(180,162,111,129)
        layers={"face":ref,"headwear":ref.copy(),"irides-l":ellipse(224,131,13,15),
                "irides-r":ellipse(152,131,13,15),"mouth":ellipse(181,208,21,13)}
        self.assertFalse(reject_false_veil(layers,ref))
        layers["headwear"][:,:,:3]=120
        self.assertEqual(reject_false_veil(layers,ref),["headwear"])
        self.assertNotIn("headwear",layers)
        layers["headwear"]=ellipse(177,77,95,36)
        layers["headwear"][:,:,:3]=120
        self.assertFalse(reject_false_veil(layers,ref))

    def test_false_backing_with_feature_openings_is_not_a_headpiece(self):
        ref=ellipse(180,162,110,129)
        layers={"face":ref,"headwear":ref.copy(),"irides-l":ellipse(224,131,13,15),
                "irides-r":ellipse(152,131,13,15),"mouth":ellipse(181,208,21,13),
                "front hair":ellipse(180,74,82,32)}
        hat=layers["headwear"]
        hat[:,:,:3]=120
        for k in ("irides-l","irides-r","mouth"):
            hat[layers[k][:,:,3]>0]=0
        # A real broad accessory with its own visible brushwork is retained.
        dressed=ref.copy()
        dressed[:155]=hat[:155]
        self.assertFalse(reject_false_veil(layers,dressed))
        self.assertEqual(reject_false_veil(layers,ref),["headwear"])

    def test_hair_stamped_on_nose_is_trimmed_without_erasing_ink(self):
        skin=np.full((20,16,4),[242,224,210,255],np.uint8)
        hair=np.zeros_like(skin)
        hair[:8]=[136,121,170,255]
        source=skin.copy()
        source[:8]=hair[:8]
        nose=np.zeros_like(skin)
        nose[4:14,4:11]=source[4:14,4:11]
        nose[4:7,7:10]=skin[4:7,7:10]
        nose[5,8]=[190,133,105,255]  # independently inferred mark
        nose[11,7]=[179,120,91,255]
        layers={"nose":nose,"front hair":hair,"face":skin}
        clear_fringe_on_nose(layers,source)
        self.assertEqual(nose[5,5,3],0)
        self.assertEqual(nose[5,8,3],255)
        self.assertEqual(nose[11,7,3],255)
        self.assertTrue(np.all(hair[:8,:,3]==255))

    def test_earwear_must_have_source_support_over_hair(self):
        ref=np.full((40,36,4),[201,188,214,255],np.uint8)
        pendant=np.zeros_like(ref)
        pendant[6:18,4:12]=[110,66,13,255]
        layers={"face":ref,"back hair":ref,"earwear":pendant}
        self.assertEqual(reject_false_veil(layers,ref),["earwear"])
        layers["earwear"]=pendant
        painted=ref.copy()
        painted[6:18,4:12]=pendant[6:18,4:12]
        self.assertFalse(reject_false_veil(layers,painted))

    def test_automatic_attachments_use_resized_canvas_and_nearest_wrist(self):
        frame=SimpleNamespace(unit=55,chin=150)
        wrists={"R":{"wrist":np.array([241,110])},"L":{"wrist":np.array([75,127])}}
        def anchor(role,layer,joints=wrists):
            return portrait_pose.automatic_attachment("auto"+role,layer[:,:,3],.5,
                                                        np.array([80,0]),frame,joints)
        tray=ellipse(288,140,68,58)
        self.assertEqual(anchor("held",tray),("handR","Prop"))
        self.assertEqual(anchor("held",tray,{}),("carried","Prop"))
        self.assertEqual(anchor("head",ellipse(86,123,12,8)),("pin","Pins"))
        self.assertEqual(anchor("head",ellipse(86,123,71,35)),("crown","Headwear"))
        self.assertEqual(anchor("wear",tray),("chest","Chest"))

    def test_duplicate_ear_on_a_tilted_head_is_not_a_floating_prop(self):
        ear=ellipse(122,91,12,20)
        layers={"ears-r":ear}
        plate=ear.copy()
        plate[:88]=0
        plate[:,:,0]-=np.uint8(8)
        self.assertEqual(portrait_pose.duplicated_ear(plate,layers,55),"ears-r")
        gold=plate.copy()
        gold[gold[:,:,3]>0,:3]=[222,160,17]
        for real in [gold,ellipse(120,100,3,5),ellipse(124,101,27,42),np.roll(plate,16,axis=1)]:
            self.assertIsNone(portrait_pose.duplicated_ear(real,layers,55))
        self.assertIsNone(portrait_pose.duplicated_ear(plate,{},55))

    def test_mislabeled_ribbons_follow_the_surface_below_the_chin(self):
        frame=SimpleNamespace(unit=55,chin=100)
        layers={"topwear":ellipse(150,155,70,44),"handwear-l":ellipse(260,150,26,64)}
        def attach(x,y):
            return portrait_pose.automatic_attachment("autohead",ellipse(x,y,9,8)[:,:,3],
                1.,np.array([0,0]),frame,{"R":{}},layers)
        self.assertEqual(attach(150,151),("chest","Chest"))
        self.assertEqual(attach(258,123),("cuffR","Dress"))
        self.assertEqual(attach(151,53),("pin","Pins"))
        self.assertEqual(portrait_pose.automatic_attachment(
            "autohead",ellipse(285,150,9,8)[:,:,3],1.,np.array([0,0]),frame,{},layers),
            ("cuffR","Dress"))

    def test_finger_support_needs_one_hand_near_a_wrist(self):
        layer=ellipse(110,125,7,4)
        piece=dict(x=100,y=110,rgba=ellipse(110,125,16,25)[110:150,100:127])
        plates={"L":piece}
        arms={"L":{"wrist":[115,95]},"R":{"wrist":[117,108]}}
        check=portrait_pose.finger_support
        self.assertEqual(check(layer,plates,arms,52),"L")
        self.assertIsNone(check(layer,{**plates,"R":piece},arms,52))
        self.assertIsNone(check(ellipse(160,125,7,4),plates,arms,52))
        self.assertIsNone(check(ellipse(110,125,27,22),plates,arms,52))

    def test_hanging_trim_needs_one_sleeve_tip(self):
        sleeve = dict(x=88,y=26,rgba=np.full((150,31,4),255,np.uint8))
        trim = ellipse(113,204,11,42)
        check = portrait_pose.hanging_support
        self.assertEqual(check(trim,{"L":sleeve},50),"L")
        self.assertIsNone(check(trim,{"L":sleeve,"R":sleeve},50))
        self.assertIsNone(check(ellipse(113,225,11,42),{"L":sleeve},50))
        self.assertIsNone(check(ellipse(113,142,11,42),{"L":sleeve},50))

    def test_severed_tip_requires_source_bridge_and_excludes_pins(self):
        hair = ellipse(155,119,74,69)
        hair[200:208,117:127]=(60,41,85,255)
        source = hair.copy()
        source[171:201,118:126]=(68,66,76,255)
        bare = hair[:,:,3].copy()
        pin = np.zeros_like(bare)
        frame = SimpleNamespace(unit=50,cx=160,cy=144,chin=189,w=360)
        check = portrait_pose.reconnect_lock_tips
        pin[186:192]=255
        self.assertEqual(check(hair,source,bare,pin,frame),0)
        pin[:]=0
        hole=source.copy()
        hole[187:192]=0
        self.assertEqual(check(hair,hole,bare,pin,frame),0)
        self.assertGreater(check(hair,source,bare,pin,frame),0)
        np.testing.assert_array_equal(hair[184:199,120],source[184:199,120])

    def test_shoulder_lock_needs_visible_strand_over_clothing(self):
        from portrait_motion import restore_shoulder_locks
        base=ellipse(125,80,38,40)
        back,shirt,front=[np.zeros_like(base) for _ in range(3)]
        back[96:218,73:93]=(39,47,52,255)
        shirt[126:230,63:198]=(179,148,156,255)
        parts={"face":base,"front hair":front,"back hair":back,"topwear":shirt}
        ref=shirt.copy()
        self.assertEqual(restore_shoulder_locks(parts,ref),0)
        ref[back[:,:,3]>0]=back[back[:,:,3]>0]
        self.assertGreater(restore_shoulder_locks(parts,ref),0)
        self.assertEqual(front[153,78,3],255)
        self.assertEqual(shirt[153,78,0],179)
        self.assertEqual(front[153,110,3],0)

    def test_head_basis_and_world_rest_pose(self):
        layers={"face":ellipse(177,155,62,72),"eyewhite-r":ellipse(145,164,12,6),
                "eyewhite-l":ellipse(199,134,12,6),"mouth":ellipse(195,190,11,4),
                "front hair":ellipse(157,92,70,34),"back hair":ellipse(163,145,89,98)}
        frame=Portrait(layers)
        p=portrait_pose.setup(Path("unused.psd"),layers,frame,Portrait)
        self.assertAlmostEqual(p.rest_roll,-29.05,delta=.1)
        self.assertLess(abs(p.slope),.03)
        for base in ([171,145],[135,116],[197,210]):
            point=p.registration@[*base,1.]
            delta=p.local(*point)*p.w*[1,-1]
            np.testing.assert_allclose(delta+[frame.px,frame.py],base,atol=1e-6)

    def test_smile_opens_in_the_correct_direction(self):
        box=(88,57,248,236)
        self.assertIsNone(_open_smile(ellipse(166,185,23,2),box))
        layers=_open_smile(ellipse(166,185,23,12),box)
        for item in layers[:2]:
            def opacity(amount):
                return item["deform"](np.array([[164.,188.]]),
                    {"ParamMouthForm":0,"ParamMouthOpenY":amount})[1]
            self.assertEqual(opacity(0),int(item["name"]=="mouth"))
            self.assertEqual(opacity(1),int(item["name"]=="mouthOpen"))

    def test_reject_puffed_sleeve_and_keep_shared_palm_pivot(self):
        p=SimpleNamespace(unit=45,chin=166,cx=177,h=360)
        layers={"handwear-r":ellipse(58,180,36,100),
                "handwear-l":ellipse(282,230,48,63)}
        p.joints=portrait_pose.raised_arms(layers,p)
        self.assertEqual(list(p.joints),["L"])
        def unchanged(xy,v):
            return xy,1
        wrist=p.joints["L"]["wrist"]
        a=portrait_pose.arm_motion(p,"L",unchanged,articulated=True)
        prop=portrait_pose.arm_motion(p,"L",unchanged,carried=True)
        hand=np.array([wrist-[0,15],wrist-[7,19]])
        for v in (-1,-.5,0,.5,1):
            control={"ParamGestureL":v}
            np.testing.assert_allclose(a(hand,control)[0],prop(hand,control)[0])

    def test_lowering_arm_hides_prop_even_when_enabled(self):
        part={"params":[]}
        params={}
        portrait_pose.visibility(part,"ParamRaiseR",params)
        portrait_pose.visibility(part,"ParamShowPlate",params)
        for raised in (0,1):
            for enabled in (0,1):
                _,alpha=part["deform"](None,dict(ParamRaiseR=raised,ParamShowPlate=enabled))
                self.assertEqual(alpha,raised*enabled)


if __name__=="__main__":
    unittest.main()
