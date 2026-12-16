"""Guard material ownership and fitted versus hanging garments."""
from types import SimpleNamespace
import unittest
import numpy as np

from portrait_occlusion import chroma_crossing, follow_opening, ownership, settle, sleeve_crossing
from portrait_body import extent, trouser_support
from portrait_skeleton import long_panel
from portrait_optics import register_shading


class CrossingTests(unittest.TestCase):
    def test_ornament_anchored_above_overpainted_hair(self):
        from auto_export import reconcile_overlap
        for scale in (1,2,4):
            hair=np.full((110,75,4),[92,80,78,255],np.uint8)
            hat=np.zeros_like(hair)
            hat[6:91,7:67]=[226,205,158,255]
            # An overfilled hat with several hair-coloured streaks touching
            # a genuine accessory, plus a tiny independent pin.
            hat[20:85,11:16]=[102,89,97,255]
            hat[39:67,28:49]=[121,97,87,255]
            hat[43:66,35:36]=hair[43:66,35:36]
            hat[92:96,60:67]=[201,222,21,255]
            hat[8,3:7]=[193,190,104,63]
            source=hair.copy()
            source[6:21,7:67]=hat[6:21,7:67]
            source[92:96,60:67]=hat[92:96,60:67]
            # White highlights inside the bow have no backing underneath.
            source[9:14,17:38]=[255,251,247,255]
            hair[9:14,17:38]=0
            def up(a):return a.repeat(scale,axis=0).repeat(scale,axis=1)
            layers={"front hair":up(hair),"headwear":up(hat)}
            reconcile_overlap(layers,up(source))
            result=layers["headwear"]
            np.testing.assert_array_equal(layers["front hair"],up(hair))
            self.assertFalse(result[29*scale:91*scale,:,3].any())
            np.testing.assert_array_equal(result[6*scale:20*scale,7*scale:67*scale],
                                          up(source[6:20,7:67]))
            np.testing.assert_array_equal(result[92*scale:96*scale,60*scale:67*scale],
                                          up(source[92:96,60:67]))

    def test_no_stale_headwear_fallback_on_complete_disagreement(self):
        from auto_export import reconcile_overlap
        for gap in (False,True):
            ref=np.full((55,73,4),[25,36,83,255],np.uint8)
            paint=np.full_like(ref,[255,250,232,255])
            hair=ref.copy()
            if gap:
                hair[5:7,5:9]=0
            layers={"headwear":paint,"front hair":hair}
            reconcile_overlap(layers,ref)
            if gap:
                result=layers["headwear"]
                self.assertEqual(np.count_nonzero(result[:,:,3]),8)
                np.testing.assert_array_equal(result[5:7,5:9],ref[5:7,5:9])
            else:
                self.assertNotIn("headwear",layers)

    def test_dark_pants_do_not_lose_belt_to_green_lining(self):
        upper = np.full((92,60,4), [34,45,30,255], np.uint8)
        pants = np.full_like(upper, [36,35,37,255])
        ref = np.full_like(upper, [39,38,40,255])
        ref[:, :10] = upper[:, :10]
        mask = np.ones(upper.shape[:2], bool)
        loss, alt, wins = chroma_crossing(upper, pants, ref, mask)
        result = ownership(upper, pants, mask, loss, alt, wins)
        self.assertTrue(result[5:-5,14:-5].all())
        self.assertFalse(result[:, :7].any())
        self.assertIsNone(chroma_crossing(upper, pants, upper, mask))
        self.assertIsNone(chroma_crossing(upper, pants, ref, mask & (np.indices(mask.shape)[0]<10)))

    def test_coat_keeps_its_edge_when_two_legs_diverge(self):
        y,x = np.indices((172,156))
        edge = 41 - y//9
        outer = (x < edge) | (x >= 156-edge)
        visible = np.minimum(x,155-x)
        upper = np.where(outer[:,:,None],[60,85,59,255],[33,39,31,255]).astype('uint8')
        upper[visible==edge-1] = (18,22,18,255)
        leg = (visible >= 28+np.maximum(y-67,0)//4)
        hidden = leg & ~outer
        shown = leg & outer
        # No front/back information below the hand except the painted seam.
        self.assertFalse(shown[120:].any())
        rear = hidden.copy()
        rear[80:113,0:40] = True
        follow_opening(upper,hidden,shown,22.,rear)
        self.assertFalse(rear[visible<edge-2].any())
        self.assertTrue(rear[visible>edge+4].all())
        # No confirmation from paint, no new slit.
        old = hidden.copy()
        flat = np.full_like(upper,[44,50,29,255])
        follow_opening(flat,hidden,shown,22.,old)
        np.testing.assert_array_equal(old,hidden)

    def test_socket_restores_visible_owner_without_stamping_hair_or_wrist(self):
        from portrait_occlusion import shoulder_seams, seam_reference
        a=np.full((140,121,4),[215,210,202,255],np.uint8)
        ref=a.copy()
        ref[34:36,33:72,:3]=[102,63,37]
        ref[85:90,45:70,:3]=[15,51,115]
        coat=dict(name="topwear",x=37,y=14,rgba=a[14:,37:].copy())
        sleeve=dict(name="handwear-r",limb="L",x=11,y=27,rgba=a[27:,11:63].copy())
        sleeve["rgba"][:6,:20,3]=0
        arm=dict(shoulder=(66,49),elbow=(60,94),wrist=(65,138))
        hair=np.zeros_like(ref)
        hair[:56,49:53,3]=255
        allowed=seam_reference(ref,{"front hair":hair})
        stack=[coat,sleeve]
        self.assertGreater(shoulder_seams(stack,{"L":arm},allowed,41),0)
        np.testing.assert_array_equal(sleeve["rgba"][34-27,60-11],ref[34,60])
        np.testing.assert_array_equal(sleeve["rgba"][34-27,51-11],a[34,51])
        np.testing.assert_array_equal(sleeve["rgba"][86-27,60-11],a[86,60])
        np.testing.assert_array_equal(coat["rgba"][34-14,60-37],a[34,60])
        self.assertEqual(shoulder_seams(stack,{"L":dict(arm,wrist=(62,33))},allowed,41),0)

    def test_sleeve_padding_cannot_open_isolated_holes_in_a_lapel(self):
        for scale in (1,3):
            front=np.full((180,143,4),255,np.uint8)
            arm=front.copy()
            arm[:,:22,3]=0
            arm[:,22,3]=100
            cut=np.zeros(arm.shape[:2],bool)
            cut[95:166,23:88]=True      # visible cuff
            cut[92:94,38:43]=True       # broken edge on cuff
            cut[16:20,91:96]=True       # weak speck surrounded by lapel
            cut[25:29,22:26]=True       # fine detail at actual sleeve edge
            vote=cut.copy()
            vote[16:19,91:96]=False
            def up(a):
                return a.repeat(scale,axis=0).repeat(scale,axis=1)
            got=sleeve_crossing(*map(up,[cut,front,arm,vote]))
            cut[16:20,91:96]=False
            np.testing.assert_array_equal(got,up(cut))

    def test_sewn_shoulder_and_returning_wrist_get_different_margins(self):
        from portrait_occlusion import sleeve_margin
        y,x=np.indices((160,120))
        cut=(x<56)&(y>18)
        shown=x>108
        arm=dict(shoulder=[109,102],elbow=[109,188],wrist=[128,224])
        cover=sleeve_margin(cut,shown,31.,arm,(54,72))
        self.assertTrue(cover[cut].all())
        self.assertFalse(cover[30,67])
        self.assertTrue(cover[116,67])
        self.assertFalse(cover[:,-1].any())
        raised=dict(arm,wrist=[121,100])
        self.assertTrue(sleeve_margin(cut,shown,31.,raised,(54,72))[30,67])

    def test_cleanup_keeps_original_brooch_outside_displaced_region(self):
        old = np.zeros((180,180),np.uint8)
        old[34:145,24:156] = 255
        old[8:10,70:72] = 255
        after = old.copy()
        after[80:92,67:140] = 0
        after[83:85,74:76] = 255
        dropped = settle(old,after)
        self.assertTrue(dropped[83,74])
        self.assertFalse(dropped[8,70])
        self.assertFalse(dropped[107,74])

    def test_two_cuffs_require_evidence_at_both_boot_shafts(self):
        trousers = np.zeros((260,180,4),np.uint8)
        trousers[22:82,38:142,3] = 255
        trousers[82:214,38:70,3] = 255
        trousers[82:214,110:142,3] = 255
        boots = np.zeros_like(trousers)
        boots[211:236,40:68,3] = 255
        def confirmed():
            return trouser_support(trousers,extent({"leg":trousers},"leg"),boots,24.)
        self.assertFalse(confirmed())
        boots[211:236,110:135,3] = 255
        self.assertTrue(confirmed())
        trousers[74:191,67:113,3] = 255
        self.assertFalse(confirmed())

    def test_floating_threads_do_not_create_a_long_coat(self):
        stance = SimpleNamespace(hip=56,unit=22,planted=True,ankle=182)
        part = np.zeros((200,100,4),np.uint8)
        part[10:68,15:83,3] = 255
        part[57:134,36:38,3] = 255
        self.assertIsNone(long_panel(part,stance))
        part[57:130,12:42,3] = 255
        self.assertAlmostEqual(long_panel(part,stance),129,delta=1.)
        stance.planted = False
        self.assertIsNone(long_panel(part,stance))

    def test_skin_patch_falls_away_but_real_and_inferred_ink_remain(self):
        skin = np.full((48,48,4),[246,228,218,255],np.uint8)
        nose = np.zeros_like(skin)
        hair = np.zeros_like(skin)
        ref = skin.copy()
        nose[8:33,12:32] = [248,229,223,255]
        nose[12:14,16:18] = nose[16,19] = [180,92,89,255]
        hair[:17,:26] = ref[:17,:26] = [180,92,89,255]
        nose[16,19] = [106,70,74,255]
        ref[26:28,21] = [164,89,55,255]
        register_shading(dict(nose=nose,face=skin,**{"front hair":hair}),ref)
        self.assertEqual(nose[12,16,3],0)
        self.assertEqual(nose[16,19,3],255)
        np.testing.assert_array_equal(nose[26,21],ref[26,21])
        self.assertLess(nose[25,16,3],46)
        self.assertEqual(nose[34,24,3],0)
