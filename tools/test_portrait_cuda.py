"""Local render backend parity. Packet validation also runs on CPU-only hosts."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

from portrait_cuda import Renderer, _scene


class PortraitRaster(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stage = self.root/"stage.json"
        self.packet = self.root/"poses.bin"
        # An opaque colour, a diagonal alpha ramp, and some transparent
        # bright texels around a dark centre. Test an atlas edge and mips.
        yy, xx = np.mgrid[:64, :64]
        tex = []
        for colour, coverage in (
            ((124, 61, 211), (xx+yy)*2),
            ((8, 36, 74), (xx-31)**2+(yy-32)**2 < 792),
            ((241, 238, 206), np.full_like(xx, 255)),
        ):
            a = np.empty((64, 64, 4), np.uint8)
            a[:, :, :3] = colour
            a[:, :, 3] = coverage * (255 if coverage.dtype == bool else 1)
            a[a[:, :, 3] == 0, :3] = (255, 0, 240)
            tex.append(str(self.root/f'{len(tex)}.png'))
            Image.fromarray(a).save(tex[-1])
        def quad(page, masks, inverted=False):
            return dict(texture=page, masks=masks, inverted=inverted,
                        uv=[[0, 1], [1, 1], [1, 0], [0, 0]],
                        tri=[0, 1, 2, 0, 2, 3, 0, 1, 2])
        self.spec = dict(origin=[0, 0], size=[32, 32], ppu=1., textures=tex, meshes=[
            quad(0, []), quad(1, []), quad(2, [0, 1]), quad(1, [0], True)])
        self.stage.write_text(json.dumps(self.spec), encoding="utf8")
        xy = np.array([[0, 0], [32, 0], [32, -32], [0, -32]], np.float32)
        with self.packet.open("wb") as stream:
            for t in range(2):
                np.array([0, 1, 2, 3] if not t else [1, 0, 3, 2], np.int32).tofile(stream)
                np.array([.33, 0, .89, .73], np.float32).tofile(stream)
                for i in range(4):
                    (xy+[i*2.16-t*.34, i*.52]).astype("f").tofile(stream)

    def test_reader_and_bad_indexes(self):
        stage, geometry, data = _scene(self.root)
        self.assertEqual(len(geometry), len(stage["meshes"]))
        self.assertEqual(data.shape, (2, 40))
        self.assertEqual(geometry[0][0][0, 1], 0.)
        del data
        mesh = self.spec["meshes"][0]
        for k, invalid in (("tri",[0, 2, 4]), ("texture", -1), ("masks", [4]),
                           ("masks",[1,1]), ("uv",[[0, float("nan")]])):
            old = mesh[k]
            mesh[k] = invalid
            self.stage.write_text(json.dumps(self.spec), encoding="utf8")
            with self.subTest(k=k), self.assertRaises(ValueError):
                _scene(self.root)
            mesh[k] = old

    def test_truncation_permutation_opacity(self):
        raw = self.packet.read_bytes()
        for sample in (raw[:-2], raw[:4]+raw[:4]+raw[8:],
                       raw[:16]+np.float32(1.25).tobytes()+raw[20:]):
            self.packet.write_bytes(sample)
            with self.assertRaises(ValueError):
                _scene(self.root)

    @unittest.skipUnless(os.name == "nt" and importlib.util.find_spec("torch"),
                         "Optional NVRTC renderer requires PyTorch on Windows")
    def test_cpu_gpu_masks_mips_order_and_shared_triangle(self):
        import torch
        if not torch.cuda.is_available() or not shutil.which("node"):
            self.skipTest("Needs CUDA 0 and node")
        script = """
const {actor}=require('./tools/live2d-video.cjs');
const a=actor(process.argv[1],32,32);
for(const z of [1,.624]){
  const g=a.draw(z,16,16).getContext('2d');
  process.stdout.write(Buffer.from(g.getImageData(0,0,32,32).data));
}
a.close();
"""
        raw = subprocess.check_output(["node", "-e", script, str(self.root)],
                                      cwd=Path(__file__).resolve().parents[1])
        cpu = np.frombuffer(raw, np.uint8).reshape(2, 32, 32, 4)
        def pm(arr):
            f = arr.astype(float)
            f[..., :3] *= f[..., 3:]/255.
            return f
        with Renderer(self.root, 32, 32, ss=1) as gpu:
            for i, scale in enumerate([1., .624]):
                image = gpu.draw(i, scale, 16., 16.)
                delta = np.abs(pm(cpu[i])-pm(image))
                self.assertLess(delta.mean(), .8)
                self.assertLess(delta.max(), 4)
                mesh = gpu.draw(i, scale, 16.,16., wire=True)
                np.testing.assert_array_equal(mesh[:,:,3],image[:,:,3])
                self.assertTrue(np.any(mesh[:,:,:3]!=image[:,:,:3]))
                np.testing.assert_array_equal(image, gpu.draw(i, scale, 16.,16.))
            self.assertFalse(gpu.draw(0, 1., 16.,16., [False]*4).any())
            with self.assertRaises(ValueError):
                gpu.draw(0, float('nan'), 16., 16.)
        with Renderer(self.root, 32, 32, ss=2) as gpu:
            a = gpu.draw(1, 1., 16.,16.)
            self.assertGreater(np.mean(a[:, :, 3]), 90.)
            self.assertTrue((a[:, :3, 3] < 120).any())
            bgr = gpu.draw(1, 1., 16.,16., bgr_on=(17,79,157))
            expected = pm(a)[:,:,:3]+(1.-a[:,:,3:]/255.)*[17,79,157]
            np.testing.assert_allclose(expected,bgr[:,:,::-1],atol=1.5)
        stage,_,data=_scene(self.root)
        with Renderer(stage,32,32,ss=2) as gpu:
            for index in (1,0,1):
                ids=data[index,:4].view(np.int32)
                gpu.update_pose(np.argsort(ids),data[index,4:])
                image=gpu.draw(0,1.,16.,16.)
                if index==1:
                    np.testing.assert_array_equal(a,image)
            with self.assertRaises(ValueError):
                gpu.update_pose([0,1],np.ones(2))
            with self.assertRaises(ValueError):
                gpu.draw(0,1.,16.,16.,bgr_on=(1,2,-4))


if __name__ == "__main__":
    unittest.main()
