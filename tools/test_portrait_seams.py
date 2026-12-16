"""Outpaint seams must be continuous in both directions, not just connected."""
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
import numpy as np
import portrait_edges as edge
import portrait_repair as repair


class SeamTests(TestCase):
    def test_only_detached_generated_dots_are_removed(self):
        raw = np.zeros((188, 153, 4), np.uint8)
        raw[28:154, 62:82] = [42, 43, 45, 255]
        raw[40:42, 41:43] = [90, 55, 62, 147]  # isolated on the source
        raw[152:155, 83:85] = [65, 44, 66, 128]  # narrow break near cuff
        raw[144:171, 114] = [65, 44, 66, 189]   # long, thin stroke
        expected = raw.copy()
        raw[150:183:8, 150:152] = [206, 205, 212, 120]
        removed = edge.clean_extension(raw, (18, 16, 114, 120))
        self.assertEqual(removed, 10)
        np.testing.assert_array_equal(raw, expected)

    def setUp(self):
        self.source=np.zeros((180,180),bool)
        self.source[:,40:133]=True
        self.full=np.zeros((260,260),bool)
        self.full[40:248,80:173]=True
        self.box=[40,40,180,180]

    def profile(self,side="bottom"):
        return edge.seam_profile(self.source,self.full,self.box,[side],92)

    def test_wider_inside_and_outside_the_seam(self):
        self.full[216:229,167:196]=True
        bad=[m for m in self.profile() if m['broken']]
        self.assertEqual(len(bad),1)
        self.assertEqual(bad[0]['error_px'],23.)
        for side in ("right","top","left"):
            self.source=np.rot90(self.source)
            self.full=np.rot90(self.full)
            report=[m for m in self.profile(side) if m['broken']]
            self.assertEqual(len(report),1)
            self.assertEqual(abs(report[0]['error_px']),23.)

    def test_track_separate_cuts_and_a_minor_highlight(self):
        self.source[:,72:95]=False
        self.full[:,112:135]=False
        self.source[:,111:113]=False
        self.full[218:,88:112]=False
        stats=self.profile()
        self.assertTrue(stats[0]['missing'])
        self.assertFalse(any(v['broken'] for v in stats[-2:]))
        self.full[218:,88:103]=True
        self.assertEqual(len(self.profile()),4)
        self.assertEqual(sum(v['broken'] for v in self.profile()),1)

    def test_blend_strip_rejects_foreign_haze_but_keeps_source_and_wisps(self):
        raw=np.zeros((140,152,4),np.uint8)
        raw[25:115:7,21]=[200,214,250,40]
        # An isolated highlight present on the original, slightly displaced.
        support=np.zeros((100,110),np.uint8)
        support[40,3]=170
        raw[60,21]=[170,182,220,30]
        raw[30:59,129]=[160,171,223,60]
        n=edge.clean_extension(raw,(20,20,110,100),source_alpha=support)
        self.assertGreater(n,9)
        self.assertEqual(np.count_nonzero(raw[:,21,3]),1)
        self.assertEqual(raw[60,21,3],30)
        self.assertTrue((raw[30:59,129,3]==60).all())

    def test_near_tangent_must_join_at_the_boundary_in_all_directions(self):
        # A sloping cuff changes five columns per row. It has no step.
        # The displaced version still overlaps, but breaks contact locally.
        for offset in (0,11,-12):
            self.full[:]=False
            self.source[:]=False
            for i in range(166,185):
                lo=85+5*(i-180)
                if i<180:
                    self.source[i,lo:157]=True
                else:
                    lo+=offset
                self.full[40+i,40+lo:40+157]=True
            for side in ("bottom","right","top","left"):
                stats=self.profile(side)
                self.assertEqual(len(stats),2)
                self.assertEqual(sum(s['broken'] for s in stats),int(offset!=0),(side,offset,stats))
                self.source=np.rot90(self.source)
                self.full=np.rot90(self.full)

    def test_noise_is_not_a_step(self):
        self.full[220,173:204]=True
        self.full[220:225,201:205]=True
        self.assertEqual(len(self.profile()),2)
        self.assertFalse(any(v['broken'] for v in self.profile()))

    def test_diagonal_does_not_need_a_square_corner(self):
        self.full[:]=False
        self.source[:]=False
        for i in range(130,196):
            lo=100-(i-130)
            self.full[i+40,lo+40:lo+98]=True
            if i<180:
                self.source[i,lo:lo+58]=True
        self.assertEqual(len(self.profile()),2)
        self.assertFalse(any(v['broken'] for v in self.profile()))

    @patch.object(repair,"PREPARE",side_effect=lambda a,mode:(a,"test"))
    def test_opaque_extension_with_full_recall_and_step_is_rejected(self,prep):
        self.full[216:229,167:196]=True
        src=Image.fromarray(np.repeat((self.source.T*255).astype('uint8')[:,:,None],4,2))
        out=Image.fromarray(np.repeat((self.full.T*255).astype('uint8')[:,:,None],4,2))
        with self.assertRaisesRegex(ValueError,"Contour mismatch at right"):
            repair.join_extension(src,out,self.box,["right"])

    @patch.object(repair,"PREPARE",side_effect=lambda a,mode:(a,"test"))
    def test_no_matte_colour_or_unrelated_interior_changes(self,prep):
        src=np.zeros((180,180,4),np.uint8)
        src[:] = [255,255,255,0]
        src[self.source.T]=[100,22,127,255]
        src[60,75]=[121,55,0,255]
        candidate=np.zeros((260,260,4),np.uint8)
        candidate[self.full.T]=[100,22,127,255]
        candidate[79,196:225]=[100,22,127,170]
        result,_=repair.join_extension(Image.fromarray(src),Image.fromarray(candidate),self.box,["right"])
        self.assertEqual(result.getpixel((115,100)),(121,55,0,255))
        pixel=result.getpixel((211,79))
        self.assertGreater(pixel[3],0)
        self.assertLess(pixel[3],170)
        self.assertEqual(pixel[:3],(100,22,127))
