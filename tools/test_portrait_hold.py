"""Use synthetic silhouettes for support, occlusion and registration checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

import portrait_hold as hold
import portrait_repair as repair


class HandTest(unittest.TestCase):
    def setUp(self):
        self.pose=np.zeros((133,4),'float32')
        for i,x,y in [(5,250,196),(6,99,196),(7,245,337),(9,267,206),(91,269,191)]:
            self.pose[i,:3]=[x,y,.82]
        self.src=np.zeros((420,440,4),np.uint8)
        # The palm and a triangular hole are independent of the prop.
        self.src[132:205,247:299]=[204,162,140,255]
        self.src[205:333,239:287]=[114,70,134,255]
        self.paint=self.src.copy()
        self.mask=np.zeros(self.src.shape[:2],np.uint8)
        self.mask[79:169,191:364]=255
        self.src[self.mask!=0]=[77,126,198,255]
        self.point=self.pose[91,:2]

    def test_support_needs_a_single_raised_arm(self):
        anchor,mirror=hold.support(self.mask,self.pose)
        np.testing.assert_array_equal(anchor,self.point)
        self.assertFalse(mirror)
        mirrored=self.pose.copy()
        mirrored[:,0]=self.src.shape[1]-1-mirrored[:,0]
        self.assertTrue(hold.support(self.mask[:,::-1],mirrored)[1])
        self.assertIsNone(hold.support(self.mask.T,self.pose))
        weak=self.pose.copy()
        weak[9,2]=.12
        self.assertIsNone(hold.support(self.mask,weak))
        two=self.pose.copy()
        two[[8,10]]=two[[7,9]]
        two[10,0]+=50
        self.assertIsNone(hold.support(self.mask,two))
        self.pose[7,1]=125
        self.assertIsNone(hold.support(self.mask,self.pose))

    def test_passthrough_and_deleted_or_sliding_hand_are_rejected(self):
        def score(paint):
            return hold.assess(self.src,paint,self.mask,173,self.point)
        self.assertEqual(score(self.paint)['wrist_retained'],1.)
        self.assertIsNone(score(self.src))
        self.assertIsNone(score(np.zeros_like(self.paint)))
        self.assertIsNone(score(np.roll(self.paint,49,axis=1)))
        erased=self.paint.copy()
        erased[self.mask>30]=0
        self.assertIsNone(score(erased))

    def test_completed_hand_is_baked_beneath_the_overlay_once(self):
        with TemporaryDirectory() as td:
            run=Path(td)
            r=run/'repair'
            r.mkdir()
            prop=self.src.copy()
            prop[:,:,3]=self.mask
            Image.fromarray(prop).save(r/'AutoHeld01.png')
            raw=Image.fromarray(self.src)
            raw.save(r/'dressed.png')
            incomplete=self.paint.copy()
            incomplete[self.mask>127]=0
            Image.fromarray(incomplete).save(r/'underpaint.png')
            box,_=hold.box_for(Image.fromarray(self.mask))
            def render(folder,tasks):
                self.assertEqual(len(tasks),2)
                for item in tasks:
                    self.assertTrue((folder/item['mask']).is_file())
                    raw.crop(box).save(folder/item['output'])
            part=dict(role='held',name='AutoHeld01')
            def matte(image,mode):
                return Image.fromarray(self.paint).crop(box),'test'
            log=hold.recover(r,raw,[part],self.pose,render,41,matte,repair.solid)
            self.assertEqual(len(log),1)
            self.assertTrue(part['completed_support'])
            self.assertIn('selected_seed',log[0])
            repair.guide(run,{'parts':[part]})
            guide=json.loads((run/'pose'/'manifest.json').read_text(encoding='utf8'))
            self.assertTrue(guide['parts'][0]['completed_support'])
            with Image.open(r/'underpaint.png') as im:
                hand=np.asarray(im)
                np.testing.assert_array_equal(hand[156,270],self.paint[156,270])
                np.testing.assert_array_equal(hand[260,244],self.paint[260,244])
            with Image.open(r/'AutoHeld01.png') as im:
                self.assertEqual(im.getpixel((270,206))[3],0)

    def test_reopen_white_background_but_keep_isolated_highlights(self):
        image=self.paint.copy()
        image[196:216,251:266]=255
        image[178:203,291:315]=255
        hold.reopen_gaps(self.src,image)
        self.assertEqual(image[205,260,3],255)
        self.assertEqual(image[192,301,3],0)

    def test_matte_does_not_keep_decoder_noise_or_damage_ink(self):
        image=self.paint.copy()
        image[104,149]=[181,201,226,108]
        image[180,245]=[33,47,52,20]
        image[180,246]=[33,47,52,125]
        hold.clean_matte(image)
        self.assertEqual(image[104,149,3],0)
        self.assertEqual(image[180,246,3],125)

    def test_hidden_ribbon_must_not_return_in_the_edit_reference(self):
        other=np.zeros_like(self.mask)
        other[38:106,127:190]=255
        raw=self.src.copy()
        raw[other!=0]=[40,180,162,255]
        ref=hold.reference(raw,self.mask,self.paint,[other],173)
        self.assertEqual(ref[66,171,3],0)
        np.testing.assert_array_equal(ref[self.mask>0],self.src[self.mask>0])

    def test_second_accessory_must_not_notch_an_already_clean_lock(self):
        ribbon=np.zeros_like(self.mask)
        ribbon[28:133,116:189]=255
        hand=self.paint.copy()
        hand[107:222,151:210]=[142,71,126,255]
        raw=self.src.copy()
        raw[ribbon!=0]=[40,180,162,255]
        cleaned=hold._decoration_region(self.mask,[ribbon],173)
        ref=hold.reference(raw,self.mask,self.paint,[ribbon],173)
        with_proof=hold.combine(ref,hand,self.paint,self.mask,[ribbon],173,removed=cleaned)
        without=hold.combine(raw,hand,self.paint,self.mask,[ribbon],173)
        np.testing.assert_array_equal(with_proof[116,182],hand[116,182])
        self.assertEqual(without[116,182,3],0)
        self.assertEqual(with_proof[42,155,3],0)

    def test_contour_snaps_out_to_the_original_ink(self):
        pic=self.src.copy()
        pic[166:168,208:340,:3]=[15,12,25]
        matte=self.mask.copy()
        matte[165:]=0
        prop=self.src.copy()
        prop[:,:,3]=matte
        self.assertGreater(hold.fit_prop(prop,pic,360),0)
        self.assertGreater(np.median(prop[166,217:330,3]),160)
        self.assertEqual(np.count_nonzero(prop[178:,:,3]),0)


if __name__=='__main__':
    unittest.main()
