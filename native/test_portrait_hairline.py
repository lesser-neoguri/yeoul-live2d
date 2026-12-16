"""A moving fringe must not reveal a stationary cut, or remove the backing of a parting."""
import unittest
from types import SimpleNamespace

import numpy as np

import portrait_hairline as line


class HairlineTest(unittest.TestCase):
    def test_forehead_follows_the_union_of_face_openings(self):
        support = np.zeros((96,100),np.uint8)
        support[:53,:] = 1
        openings = []
        for u in (31,49,67):
            window = np.zeros_like(support)
            window[55:,19:81] = 1
            window[38:60,u-6:u+7] = 1
            window[10:26,42:54] = 1
            openings.append(line.exposed_skin(window))
        weight = line.swept_opening(openings,support)
        self.assertTrue(np.all(weight[43,[31,49,67]]>.99))
        self.assertFalse(weight[15,47])
        self.assertFalse(weight[32,10])
        self.assertFalse(weight[0].any())

    def test_detached_crack_and_registered_temple_ink_have_priority(self):
        support = np.ones((80,100),np.uint8)
        exposed = line.exposed_skin(support)
        crack = np.zeros_like(support)
        crack[29:37,26:35] = 1
        w = line.swept_opening([exposed,line.exposed_skin(crack)],support,[(72.7,39.1)])
        self.assertEqual(w[31,29],0)
        self.assertEqual(w[39,72],0)
        self.assertGreater(w[40,35],.8)
        self.assertEqual(w[42,0],0)

    def test_no_neutral_leak_and_subpixel_noise_do_not_change_the_crown(self):
        support = np.zeros((50,80),np.uint8)
        support[:17] = 1
        window = np.zeros_like(support)
        window[17:,:] = 1
        window[11:17,37] = 1
        self.assertFalse(line.swept_opening([line.exposed_skin(window)],support).any())

    def test_texture_and_working_art_follow_one_clearance_field(self):
        before = np.full((12,14,4),185,np.uint8)
        plate = dict(x=20,y=10,rgba=before,texels=np.repeat(np.repeat(before,4,0),4,1))
        field = np.zeros((12,22),np.float32)
        field[2:8,6:10] = 1.
        line.apply_clearance(plate, dict(x=17,y=12), field)
        self.assertTrue(np.all(plate["rgba"][4:10,3:7,3]==0))
        self.assertTrue(np.all(plate["texels"][19:36,15:26,3]==0))
        self.assertTrue(np.all(plate["texels"][:12,:,3]==185))
        self.assertGreater(plate["texels"][16,18,3],0)
        self.assertLess(plate["texels"][16,18,3],185)
        self.assertTrue(np.all(plate["texels"][:,:,:3]==185))
        self.assertTrue(np.all(before==185))

    def test_packed_hd_samples_remain_registered_on_rotated_vertices(self):
        plate = dict(rgba=np.full((4,7,4),255,np.uint8),density=4,u=80,v=104,
                     texels=np.full((16,28,4),255,np.uint8))
        coords = np.array([[0,0],[7,0],[0,4],[7,4]],np.float64)
        uv = (coords*4+[80,104])/[512,-512]+[0,1]
        rotation = np.array([[.6,-.8],[.8,.6]])
        model = SimpleNamespace(uv=[uv],xy=[coords@rotation/[50,-50]],
                                origin=[9,12],ppu=SimpleNamespace(value=50))
        local,project = line.sampler(model,0,plate,512)
        self.assertEqual(len(local),112)
        np.testing.assert_allclose(project(),local@rotation+[9,12],atol=1e-5)
        model.xy[0] += [.1,.1]
        np.testing.assert_allclose(project(),local@rotation+[14,7],atol=1e-5)


if __name__ == "__main__":
    unittest.main()
