"""Save a live tuning as another runtime package without resplitting a picture.

Only the two default-value floats are mutable. Use the writer's layout and
verify the result against the actual runtime, including a new pose. Large
exports can contain hundreds of megabytes of keyforms. Leave them in bytes.
"""
import argparse
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from live2d_video import ROOT, Runtime
from moc3.io import BODY_OFFSET, HEADER_SIZE, MAGIC, Moc3, NUM_SOT, COUNT_IDX


KNOBS = ("ParamHairPower","ParamClothPower")


def adjusted(blob, values):
    if (blob[:4] != MAGIC or len(blob)<BODY_OFFSET or blob[5]!=0
            or blob[4]!=Moc3().version):
        raise ValueError("Expected a Studio export")
    if (not values or set(values)-set(KNOBS)
            or any(type(v) is not int or not 0<=v<=100 for v in values.values())):
        raise ValueError("Unsupported adjustment")
    offsets=struct.unpack_from("<%dI"%NUM_SOT,blob,HEADER_SIZE)
    table={name:offsets[i] for i,(name,*_) in enumerate(Moc3(version=blob[4]).layout())}
    count,=struct.unpack_from("<i",blob,table["count_info"]+4*COUNT_IDX["parameters"])
    start=table["param_src.id"]
    low,high,default=[table["param_src."+k+"_value"] for k in ("minimum","maximum","default")]
    if not (1<=count<=65535 and BODY_OFFSET<=start and start+count*64<=high
            and high+count*4<=low and low+count*4<=default and default+count*4<=len(blob)):
        raise ValueError("Unknown parameter table")
    out=bytearray(blob)
    changed={}
    for i in range(count):
        name=blob[start+i*64:start+(i+1)*64].split(b"\0",1)[0].decode("ascii")
        if name in values:
            if (name in changed or struct.unpack_from("<f",blob,low+i*4)[0]!=0.
                    or struct.unpack_from("<f",blob,high+i*4)[0]!=100.):
                raise ValueError("Unexpected range or duplicate power parameter")
            struct.pack_into("<f",out,default+i*4,values[name])
            changed[name]=values[name]
    if not changed:
        raise ValueError("This export has no motion controls")
    return out,changed


def verify(folder, moc, pose):
    dll=ROOT/".venv"/"psm.dll"
    manifest=folder/"AutoAvatar.model3.json"
    old=Runtime(dll,manifest)
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        (tmp/"AutoAvatar.moc3").write_bytes(moc)
        path=tmp/manifest.name
        path.write_bytes(manifest.read_bytes())
        new=Runtime(dll,path)
        if old.ids!=new.ids or old.names!=new.names:
            raise ValueError("Runtime schema changed")
        expect=np.array(old.base)
        for name,v in pose.items():
            expect[old.index[name]]=v
        if not np.array_equal(new.base,expect):
            raise ValueError("Power defaults do not match")
        dynamic={name:.31 for name in old.ids if name.startswith(("ParamCloth","ParamHair")) and name not in KNOBS}
        for controls in ({},{"ParamAngleX":24.,"ParamAngleY":-18.,**dynamic}):
            if not np.allclose(old.pose({**controls,**pose}),new.pose(controls),rtol=0.,atol=1.e-6):
                raise ValueError("Geometry differs from live preview")


def export(job, output, hair, cloth):
    folder=job/"run"/"portrait-rig"
    filename="AutoAvatar.moc3"
    original=(folder/filename).read_bytes()
    moc,applied=adjusted(original,dict(zip(KNOBS,(hair,cloth))))
    verify(folder,moc,applied)
    src="AutoAvatar-"+job.name[:8]+"/"
    dst=src[:-1]+f"-H{hair}-C{cloth}/"
    with ZipFile(job/"model.zip") as archive:
        if archive.read(src+filename)!=original:
            raise ValueError("Runtime and saved package differ")
        with ZipFile(output,"x",ZIP_DEFLATED,compresslevel=1) as out:
            for k in archive.namelist():
                if not k.startswith(src) or ".." in k or "\\" in k:
                    raise ValueError("Invalid package entry")
                data=moc if k==src+filename else archive.read(k)
                out.writestr(dst+k[len(src):],data)
    return applied


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("hair",type=int)
    parser.add_argument("cloth",type=int)
    args=parser.parse_args()
    print(json.dumps(export(args.job,args.output,args.hair,args.cloth)))
