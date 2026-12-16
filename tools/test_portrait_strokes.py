"""Small synthetic mattes exercise grain following and material assignment."""
import unittest
import numpy as np

from draft_hair import _attach_fragments, _grain, _routes
from hair_matte import remove_flecks


class Strokes(unittest.TestCase):
    def test_disconnected_speck_in_a_lock_follows_its_moving_neighbour(self):
        a=np.zeros((100,80),np.int32)
        a[:10,20:60]=1
        a[10:90,20:40]=2
        a[10:90,40:60]=3
        a[47:49,27:29]=3
        a[20:40,33]=3       # a genuine slender lock
        a[60,68]=3           # separated by a real gap
        out=_attach_fragments(a,104)
        np.testing.assert_array_equal(a>0,out>0)
        np.testing.assert_array_equal(out==1,a==1)
        self.assertTrue((out[47:49,27:29]==2).all())
        self.assertEqual(out[60,68],3)
        self.assertTrue((out[20:40,33]==3).all())
        np.testing.assert_array_equal(_attach_fragments(out,104),out)

    def test_routes_follow_oblique_ink_in_either_direction(self):
        y,x=np.indices((68,68))
        for sign in (-1,1):
            v=x if sign==1 else 67-x
            gray=((v-y)%8<2).astype('float32')*160.
            grain=_grain(gray,80)
            select=((v==16)|(v==48))&(y==6)
            domain=np.ones_like(select)
            ids,_,owner=_routes(domain,select,np.ones_like(gray),grain,10.)
            # Projection on the diagonal reaches the further of two
            # geometrically close seeds. It must not jump to a nearer one.
            point=(y==36)&(v==46)
            root=(y==6)&(v==16)
            self.assertEqual(owner[ids[point][0]],ids[root][0])
            _,_,plain=_routes(domain,select,np.ones_like(gray),_grain(gray*0,80),10.)
            self.assertNotEqual(plain[ids[point][0]],ids[root][0])

    def test_keep_translucent_thread_and_disconnected_long_wisp(self):
        image=np.zeros((240,224,4),np.uint8)
        a=image[:,:,3]
        a[25:183,38:181]=248
        a[188:190,60:62]=246
        a[186:221,44]=190
        a[183:196,100]=9
        a[196:198,99:101]=246
        a[230:232,159:161]=245
        self.assertEqual(remove_flecks(image),4)
        self.assertEqual(a[189,61],0)
        self.assertEqual(a[191,44],190)
        self.assertEqual(a[197,100],246)
        self.assertEqual(a[230,159],245)
        self.assertEqual(remove_flecks(image),0)
