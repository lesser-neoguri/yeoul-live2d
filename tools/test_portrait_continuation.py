"""Continuation of an object that crosses a close-up crop."""
import unittest
import numpy as np
import cv2
import portrait_continuation as carry


class Continuation(unittest.TestCase):
    def setUp(self):
        self.plate=np.full((440,360,4),246,np.uint8)
        self.plate[:,:,3]=255
        self.prop=np.zeros(self.plate.shape[:2],np.uint8)
        self.prop[85:152,125:198]=255
        self.prop[148:163,154:168]=255
        self.plate[self.prop>0,:3]=[72,59,103]
        cv2.rectangle(self.plate,(157,163),(164,259),(171,170,178,255),-1)
        self.pose=np.zeros((133,4))
        self.pose[[5,6,8,10],:3]=[[264,116,1],[106,116,1],[57,250,1],[114,278,1]]
        self.pose[112:133,:3]=[[159+i%6,261+4*(i%6),.88] for i in range(21)]
        self.clip={"original_box":[5,2,347,161]}

    def request(self):
        return carry.request(self.prop,self.pose,self.clip)

    def test_complete_prop_and_missing_wrist_are_left_alone(self):
        self.assertTrue(self.request())
        self.pose[10,2]=0
        self.assertIsNone(self.request())
        self.pose[10,2]=.9
        self.prop[151:]=0
        self.assertIsNone(self.request())

    def test_two_hands_and_bad_line(self):
        self.pose[91:112]=self.pose[112:133]
        self.pose[9]=self.pose[10]
        self.assertIsNone(self.request())
        self.pose[91:112,2]=0
        unpainted=np.full_like(self.plate,255)
        self.assertIsNone(carry.predict(unpainted,self.prop,self.request(),None))

    def test_consensus_and_contact(self):
        def segment(frame,probes,labels):
            logits=np.repeat(np.where(frame[:,:,0]==171,3.,-3.).astype("float32")[None,None],3,0)
            return logits,np.full((3,1),.85)
        req=self.request()
        win,add,info=carry.predict(self.plate,self.prop,req,segment)
        self.assertGreater(info["support"],1)
        np.testing.assert_array_equal(add,self.plate[win][:,:,0]==171)
        contact=carry.link(req,add,self.pose)
        self.assertEqual(contact["side"],"L")
        self.assertLess(np.linalg.norm(np.subtract(contact["contact"],[160,259])),1)
        self.pose[8,2]=.2
        self.assertIsNone(carry.link(req,add,self.pose))
        def single(*args):
            masks,scores=segment(*args)
            scores[1:]=.02
            return masks,scores
        self.assertIsNone(carry.predict(self.plate,self.prop,req,single))

    def test_reject_visible_copy_and_accept_restored_garment(self):
        added=self.plate[:,:,0]==171
        cover=(self.prop>0)|added
        def review(paint):
            return carry.review(self.plate,paint,cover,added,80)
        clean=self.plate.copy()
        clean[added,:3]=246
        self.assertIsNone(review(clean))
        clean[cover,:3]=246
        self.assertIsNotNone(review(clean))
        clean[added]=self.plate[added]
        self.assertIsNone(review(clean))


if __name__=="__main__":
    unittest.main()
