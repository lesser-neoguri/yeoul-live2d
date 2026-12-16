"""Optional GPU 0 rasterizer for the native model's registered pose packets.

Uses the NVRTC shipped with the local CUDA build of PyTorch. No toolchain,
package download, new CUDA context or GPU selection by free memory.
"""
import ctypes as ct
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def _check(rc,operation):
    if rc:
        raise RuntimeError(f"{operation} failed ({rc})")


class Kernels:
    def __init__(self,torch):
        major,minor=torch.cuda.get_device_capability(0)
        lib=Path(torch.__file__).parent/"lib"
        libs=sorted(p for p in lib.glob("nvrtc64_*.dll") if ".alt." not in p.name)
        if os.name!="nt" or not libs:
            raise RuntimeError("No local torch NVRTC")
        nv=ct.WinDLL(str(libs[0]))
        self.driver=ct.WinDLL("nvcuda.dll")
        source=Path(__file__).with_suffix(".cu").read_bytes()
        program=ct.c_void_p()
        _check(nv.nvrtcCreateProgram(ct.byref(program),source,b"portrait_cuda.cu",0,None,None),"nvrtcCreateProgram")
        try:
            arch=f"--gpu-architecture=compute_{major}{minor}".encode("ascii")
            options=(ct.c_char_p*2)(arch,b"--std=c++14")
            size=ct.c_size_t()
            status=nv.nvrtcCompileProgram(program,len(options),options)
            if status:
                nv.nvrtcGetProgramLogSize(program,ct.byref(size))
                log=ct.create_string_buffer(size.value)
                nv.nvrtcGetProgramLog(program,log)
                raise RuntimeError(log.value.decode("utf8","replace")[:500])
            _check(nv.nvrtcGetPTXSize(program,ct.byref(size)),"PTX length")
            code=ct.create_string_buffer(size.value)
            _check(nv.nvrtcGetPTX(program,code),"PTX compilation")
        finally:
            nv.nvrtcDestroyProgram(ct.byref(program))
        self.module=ct.c_void_p()
        _check(self.driver.cuModuleLoadData(ct.byref(self.module),code),"CUDA loading")
        self.stream=ct.c_void_p(torch.cuda.current_stream(0).cuda_stream)
        self.launch=self.driver.cuLaunchKernel
        self.functions={}
        for name in ("paint","halve","resolve","backdrop"):
            f=ct.c_void_p()
            _check(self.driver.cuModuleGetFunction(ct.byref(f),self.module,name.encode()),name)
            self.functions[name]=f

    def prepare(self,key,n,*values):
        args=[ct.c_int(v) if isinstance(v,int) else ct.c_float(v) if isinstance(v,float)
              else ct.c_void_p(v.data_ptr()) for v in values]
        pointers=(ct.c_void_p*len(args))(*(ct.addressof(a) for a in args))
        # Driver arguments point to the scalar objects, so retain their
        # lifetimes until after the last repeated launch.
        return args,(self.functions[key],(n+127)//128,1,1,128,1,1,0,self.stream,pointers,None)

    def run(self,key,n,*values):
        if n:
            args,call=self.prepare(key,n,*values)
            _check(self.launch(*call),key)

    def close(self):
        if self.module:
            self.driver.cuModuleUnload(self.module)
            self.module=None


def _scene(folder):
    """Validate the generated geometry before issuing raw CUDA launches."""
    stage=folder if isinstance(folder,dict) else json.loads((Path(folder)/"stage.json").read_text(encoding="utf-8"))
    meshes=stage["meshes"]
    n=len(meshes)
    if (not n or len(stage["origin"])!=2 or not np.isfinite(stage["origin"]).all()
            or not 0 < stage["ppu"] < 1.e7):
        raise ValueError("Invalid render scene")
    geometry=[]
    vertices=0
    for m in meshes:
        texture=m["texture"]
        if type(texture) is not int or not 0<=texture<len(stage["textures"]):
            raise ValueError("Bad texture index")
        if (any(type(i) is not int or not 0<=i<n for i in m["masks"])
                or len(set(m["masks"]))!=len(m["masks"])):
            raise ValueError("Bad stencil source")
        uv=np.array(m["uv"],np.float32)
        if uv.ndim!=2 or uv.shape[1]!=2 or not np.isfinite(uv).all():
            raise ValueError("Bad texture coordinates")
        uv[:,1]=1-uv[:,1]
        idx=np.asarray(m["tri"]).reshape(-1,3)
        if idx.size and (idx.dtype.kind not in "iu" or idx.min()<0 or idx.max()>=len(uv)):
            raise ValueError("Bad vertex index")
        geometry.append((uv,idx.astype(np.int32)))
        vertices+=len(uv)
    stride=2*(n+vertices)
    if isinstance(folder,dict):
        # The try-on window owns a single pose, updated in place.
        frames=np.zeros((1,stride),dtype=np.float32)
        frames[0,:n].view(np.int32)[:]=np.arange(n)
        return stage,geometry,frames
    path=Path(folder)/"poses.bin"
    length=path.stat().st_size
    if length==0 or length%(4*stride):
        raise ValueError("Incomplete pose packet")
    frames=np.memmap(path,np.float32,"c").reshape(-1,stride)
    # Check the small permutation and opacity headers up front. Validate
    # vertex floats lazily, as thumbnails often need just one frame.
    order=frames[:,:n].view(np.int32)
    if not (np.sort(order,axis=1)==np.arange(n)).all():
        raise ValueError("Invalid draw order")
    opacity=frames[:,n:2*n]
    if not ((opacity>=-.001)&(opacity<=1.001)).all():
        raise ValueError("Invalid mesh opacity")
    return stage,geometry,frames


class Renderer:
    def __init__(self,folder,width,height,ss=2):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 0 unavailable")
        if ss not in (1,2) or min(width,height)<1 or width*height*ss*ss>36000000:
            raise ValueError("Unsupported render dimensions")
        stage,geometry,self.frames=_scene(folder)
        torch.cuda.set_device(0)
        self.torch=torch
        self.width,self.height,self.ss=width,height,ss
        self.w,self.h=width*ss,height*ss
        self.origin=stage["origin"]
        self.ppu=stage["ppu"]
        self.meshes=stage["meshes"]
        self.n=len(self.meshes)
        self.masks={group:i for i,group in enumerate(sorted({tuple(p["masks"]) for p in self.meshes if p["masks"]}))}
        self.stencils=[(i,index) for group,index in self.masks.items() for i in group]
        def new(shape,dtype):
            return torch.empty(shape,dtype=dtype,device="cuda:0")
        self.stamp=new((self.h,self.w),torch.int32)
        self.screen=new((self.h,self.w,4),torch.float32)
        self.target=new((height,width,4),torch.uint8)
        self.background=None
        self.opacities=new(self.n,torch.float32)
        self.plan=None
        if len(self.masks)*self.w*self.h >= 2**31:
            raise ValueError("Stencil plane exceeds addressable range")
        self.mask=new((max(1,len(self.masks)),self.h,self.w),torch.float32)
        self.indices=[]
        self.uv=[]
        self.offset=[0]
        for uv,idx in geometry:
            self.uv.append(torch.from_numpy(uv).cuda())
            self.indices.append(torch.from_numpy(idx).cuda())
            self.offset.append(self.offset[-1]+len(uv))
        self.xy=new((self.offset[-1],2),torch.float32)
        self.source=torch.from_numpy(self.frames[:,2*self.n:].reshape(len(self.frames),-1,2))
        self.k=Kernels(torch)
        try:
            self.textures=[self._atlas(f) for f in stage["textures"]]
        except Exception:
            self.close()
            raise

    def _atlas(self,path):
        torch=self.torch
        with Image.open(path) as im:
            pixels=torch.from_numpy(np.array(im.convert("RGBA")))
        h,w=pixels.shape[:2]
        width,height=w,h
        sizes=[w*h]
        while len(sizes)<4 and w%2==0 and h%2==0:
            w,h=w//2,h//2
            sizes.append(w*h)
        atlas=torch.empty((sum(sizes),4),dtype=torch.uint8,device="cuda:0")
        atlas[:sizes[0]].copy_(pixels.reshape(-1,4))
        offset=0
        for i,n in enumerate(sizes[1:],1):
            front=offset+sizes[i-1]
            self.k.run("halve",n,atlas[offset:],atlas[front:],width>>i,height>>i)
            offset=front
        return atlas,width,height,len(sizes)-1

    def update_pose(self,order,values):
        """Update an in-memory stage without re-uploading or rebuilding the atlases."""
        if (len(self.frames)!=1 or len(order)!=self.n or not np.isfinite(order).all()
                or len(values)!=self.frames.shape[1]-self.n):
            raise ValueError("Pose does not match live stage")
        self.frames[0,:self.n].view(np.int32)[:]=np.argsort(order)
        self.frames[0,self.n:]=values

    def _paint_plan(self,order,wire):
        """Cache stable launch descriptors for the current drawable order."""
        calls=[]
        tag=0
        for i,mask in [*self.stencils,*((j,-1) for j in order)]:
            mesh=self.meshes[i]
            pos=self.xy[self.offset[i]:]
            count=len(self.indices[i])
            if not count:
                continue
            tex=self.textures[mesh["texture"]]
            clip=self.masks.get(tuple(mesh["masks"]),-1)
            # Bit zero is the stencil operation. The higher bits carry the
            # sample scale only in the interactive mesh view.
            flags=int(mesh["inverted"]) | ((self.ss if wire else 0)<<1)
            for claim in (1,0):
                calls.append(self.k.prepare("paint",32*count,pos,self.uv[i],self.indices[i],*tex,
                           count,self.w,self.h,tag,claim,self.opacities,i,mask,flags,
                           clip,self.stamp,self.screen,self.mask))
            tag+=count
        return order,calls,wire

    def draw(self,index,scale,cx,cy,include=None,*,bgr_on=None,wire=False):
        """Return straight RGBA or, with an RGB backdrop, an opaque BGR frame."""
        frame=self.frames[index]
        order=frame[:self.n].view(np.int32).tolist()
        if (not np.isfinite([scale,cx,cy]).all() or scale<=0
                or not np.isfinite(frame[2*self.n:]).all()):
            raise ValueError("Invalid pose or camera")
        opacity=frame[self.n:2*self.n].clip(0.,1.)
        if include is not None:
            if np.shape(include)!=(self.n,):
                raise ValueError("Unexpected layer selection")
            opacity[~np.asarray(include,dtype=bool)]=0.
        self.opacities.copy_(self.torch.from_numpy(opacity))
        scale*=self.ss
        self.xy.copy_(self.source[index])
        self.xy[:,0].mul_(self.ppu*scale).add_(self.w/2+(self.origin[0]-cx)*scale-.5)
        self.xy[:,1].mul_(-self.ppu*scale).add_(self.h/2+(self.origin[1]-cy)*scale-.5)
        self.screen.zero_()
        self.stamp.zero_()
        self.mask.zero_()
        if self.plan is None or self.plan[0]!=order or self.plan[2]!=wire:
            self.plan=self._paint_plan(order,wire)
        for _,call in self.plan[1]:
            _check(self.k.launch(*call),"paint")
        if bgr_on is not None:
            if len(bgr_on)!=3 or any(type(v)!=int or not 0<=v<=255 for v in bgr_on):
                raise ValueError("Invalid backdrop")
            if self.background is None:
                self.background=self.target.new_empty((self.height,self.width,3))
            self.k.run("backdrop",self.height*self.width,self.screen,self.background,self.width,self.height,self.ss,*bgr_on)
            return self.background.cpu().numpy()
        self.k.run("resolve",self.height*self.width,self.screen,self.target,self.width,self.height,self.ss)
        return self.target.cpu().numpy()

    def close(self):
        self.torch.cuda.synchronize(0)
        self.k.close()
        self.source=None
        self.frames=None
        self.opacities=self.plan=self.background=None
        self.screen=self.mask=self.stamp=self.target=self.xy=None
        self.indices=self.uv=self.textures=None

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
