"""Offline whole-body landmarks and relative depth in registered painting coordinates."""
from pathlib import Path
import argparse
import hashlib
import os
import sys
import json

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
MODELS=Path(os.environ.get("YEOUL_STRUCTURE_MODELS","I:/MODELS/Yeoul-Structure"))
ORT=ROOT/".local/structure-ort"
POSE="dw-ll_ucoco_384.onnx"
JOINTS="nose eye_R eye_L ear_R ear_L shoulder_R shoulder_L elbow_R elbow_L wrist_R wrist_L hip_R hip_L knee_R knee_L ankle_R ankle_L".split()
# DWPose anatomical left is screen right for an uncrossed frontal skeleton.
PAIRS=[(i,i+1) for i in range(1,17,2)]+[(17+i,20+i) for i in range(3)]
PAIRS+=[(91+i,112+i) for i in range(21)]
PAIRS+=[(23+i,23+j) for i,j in [*[(i,16-i) for i in range(8)],
    *[(i,43-i) for i in range(17,22)],(31,35),(32,34),(36,45),(37,44),(38,43),
    (39,42),(40,47),(41,46),(48,54),(49,53),(50,52),(55,59),(56,58),(60,64),(61,63),(65,67)]]

def registered(path):
    im=np.asarray(Image.open(path).convert("RGBA"))
    a=im[:,:,3:]/255.
    return np.rint(im[:,:,:3]*a+247*(1-a)).astype('uint8'),im[:,:,3]

def available():
    files=(POSE,"config.json","model.safetensors","preprocessor_config.json","anime-hrnet.safetensors")
    return all((MODELS/f).is_file() for f in files) and (ORT/"onnxruntime").is_dir() and (ORT/"anime_face_detector").is_dir()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_pose():
    sys.path.insert(0,str(ORT))
    import torch
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Analysis requires GPU 0 only")
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.log_severity_level=3
    session=ort.InferenceSession(str(MODELS/POSE),sess_options=options,
                                providers=[("CUDAExecutionProvider",{"device_id":0,"cudnn_conv_algo_search":"HEURISTIC"})])
    if session.get_providers()[0]!="CUDAExecutionProvider":
        raise RuntimeError("DWPose could not load CUDA on GPU 0")
    return session

def infer_pose(session,rgb,alpha,padding=(1.05,1.21)):
    x,y,w,h=cv2.boundingRect((alpha>110).astype("uint8"))
    if not w or not h:
        raise ValueError("Empty portrait")
    # Use multiple crops to quantify instability at occlusions and clipped limbs.
    crops=[]
    for pad in padding:
        zoom=min(288/w,384/h)/pad
        offset=np.array([144.,192.])-zoom*np.array([x+.5*w,y+.5*h])
        affine=np.column_stack((zoom*np.eye(2),offset))
        src=cv2.warpAffine(rgb,affine,(288,384),borderValue=(247,)*3)
        crops.extend([(src,zoom,offset,False),(src[:,::-1],zoom,offset,True)])
    batch=np.asarray([c[0] for c in crops],np.float32)
    batch=(batch-[123.675,116.28,103.53])/[58.395,57.12,57.375]
    a,b=session.run(None,{"input":batch.transpose(0,3,1,2).astype("float32")})
    coords=np.stack([a.argmax(2)/2.,b.argmax(2)/2.],axis=2)
    scores=np.minimum(a.max(2),b.max(2)).clip(0,1)
    flip=np.arange(133)
    for i,j in PAIRS:
        flip[i],flip[j]=j,i
    for i,(_,zoom,offset,reverse) in enumerate(crops):
        if reverse:
            coords[i,:,0]=287-coords[i,:,0]
            coords[i],scores[i]=coords[i,flip],scores[i,flip]
        coords[i]=(coords[i]-offset)/zoom
    med=np.median(coords,axis=0)
    err=np.linalg.norm(coords-med,axis=2)
    weight=(scores+.001)**2/(1+(err/(.034*h))**2)
    xy=(coords*weight[:,:,None]).sum(0)/weight.sum(0)[:,None]
    dispersion=np.median(err,axis=0)
    confidence=scores.mean(0)/(1+(dispersion/(.034*h))**2)
    confidence[(xy[:,0]<0)|(xy[:,1]<0)|(xy[:,0]>=alpha.shape[1])|(xy[:,1]>=alpha.shape[0])]=0
    return np.column_stack((xy,confidence,dispersion)).round(4)

def infer_depth(rgb):
    import torch
    from transformers import AutoModelForDepthEstimation,AutoImageProcessor
    model=AutoModelForDepthEstimation.from_pretrained(str(MODELS),local_files_only=True).eval().to("cuda:0")
    processor=AutoImageProcessor.from_pretrained(str(MODELS),local_files_only=True)
    with torch.inference_mode():
        x=processor(images=[rgb,rgb[:,::-1].copy()],return_tensors="pt").pixel_values.to("cuda:0")
        z=model(pixel_values=x).predicted_depth.cpu().numpy()
    z=np.stack([z[0],z[1,:,::-1]])
    return np.stack([cv2.resize(v,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_CUBIC) for v in z])

def infer_face(source,rgb):
    # The skin segmentation provides the ROI, even for profiles with only one iris.
    from anime_face_detector._landmark import load_landmark_model
    meta=source.parent.with_suffix(".psd.json")
    x,y,r,b=json.loads(meta.read_text(encoding="utf8"))["parts"]["face"]["xyxy"]
    w,h=r-x,b-y
    boxes=np.array([[x,y,r,b],[x,y+.2*h,r,b],[x-.1*w,y,r+.1*w,b+.03*h]],np.float32)
    model=load_landmark_model(str(MODELS/"anime-hrnet.safetensors"),device="cuda:0")
    return model.detect(rgb[:,:,::-1].copy(),boxes)

def measure(source,out,pose_only=False):
    out.mkdir(parents=True,exist_ok=True)
    rgb,alpha=registered(source)
    session=load_pose()
    pts=infer_pose(session,rgb,alpha)
    del session
    import torch
    if not pose_only:
        np.save(out/"hrnet.npy",infer_face(source,rgb))
        z=infer_depth(rgb)
        good=alpha>130
        lo,hi=np.percentile(z[:,good],[2,98])
        if not hi>lo or not np.isfinite(z).all():
            raise ValueError("Invalid depth output")
        z=(z-lo)/(hi-lo)
        depth=z.mean(0).clip(0,1)
        confidence=np.exp(-np.abs(z[0]-z[1])*4)*(alpha/255.)
        np.savez_compressed(out/"depth.npz",near=depth.astype(np.float16),confidence=confidence.astype(np.float16))
        Image.fromarray(np.rint(255*depth*good).astype("uint8")).save(out/"depth.png")
    report=dict(schema=1,source_sha256=digest(source),size=[rgb.shape[1],rgb.shape[0]],
                face=None if pose_only else "anime-face-detector-hrnetv2",
                pose="DWPose-WholeBody-384",depth=None if pose_only else "Depth-Anything-V2-Small",
                gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),landmarks=pts.tolist(),
                joints={name:pts[i].tolist() for i,name in enumerate(JOINTS)})
    (out/"landmarks.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("Local structure: 133 landmarks on GPU 0",report["gpu_uuid"],flush=True)
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pose-only",action="store_true")
    args=parser.parse_args()
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="0",HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1",HF_HUB_DISABLE_PROGRESS_BARS="1")
    measure(args.input,args.output,args.pose_only)
