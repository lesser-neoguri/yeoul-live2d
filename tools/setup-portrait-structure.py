"""Install or verify local face, pose and depth assets for the portrait worker."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from portrait_structure import MODELS, ORT, POSE
from portrait_segment import NAME as SAM2
from portrait_traits import NAME as TAGGER,folder as trait_folder

SAM_REPO="facebook/sam2.1-hiera-large"
SAM_REVISION="665f8e2ad61cf5f53d65644ff27c8ee525124610"

TAG_REPO="SmilingWolf/wd-swinv2-tagger-v3"
TAG_REVISION="627aef95638667ddcaa3ac8ae625e88ea5b02f51"
DEPTH="depth-anything/Depth-Anything-V2-Small-hf"
WEIGHTS={
    TAGGER+"/config.json":(TAG_REPO,"config.json",
                            "ddcdd28facc40ee8d0ef4b16ee3e7c70e4d7b156aff7b0f2ccc180e617eda795"),
    TAGGER+"/selected_tags.csv":(TAG_REPO,"selected_tags.csv",
                                 "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"),
    TAGGER+"/model.safetensors":(TAG_REPO,"model.safetensors",
                                 "39fe04000d5907a0a7616df54af744d43fbd70b5fba7abc3135d3675734c03ef"),
    SAM2+"/config.json":(SAM_REPO,"config.json",
                        "00446988cf4d617118d2d347eabe2c46aebed744628facdd540508be30b69ec3"),
    SAM2+"/processor_config.json":(SAM_REPO,"processor_config.json",
                        "f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d"),
    SAM2+"/preprocessor_config.json":(SAM_REPO,"preprocessor_config.json",
                        "6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d"),
    SAM2+"/model.safetensors":(SAM_REPO,"model.safetensors",
                        "dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230"),
    POSE:("yzd-v/DWPose",POSE,"724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843"),
    "anime-hrnet.safetensors":("hysts/anime-face-detector-hrnetv2","model.safetensors",
                               "e71271376406a743c01528a0460637fcc06e72aeeea583f85007cc72dc8b7a4a"),
    "config.json":(DEPTH,"config.json","c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75"),
    "preprocessor_config.json":(DEPTH,"preprocessor_config.json",
                                "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84"),
    "model.safetensors":(DEPTH,"model.safetensors","3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"),
}
PACKAGES=["onnxruntime-gpu==1.23.2","anime-face-detector==0.1.0","protobuf","flatbuffers","coloredlogs","humanfriendly"]


def verify(path,expected):
    with path.open("rb") as file:
        checksum=hashlib.file_digest(file,"sha256").hexdigest()
    if checksum!=expected:
        raise ValueError(f"Unexpected checksum for {path}")
    print(path.name,checksum)


def main(check):
    if not check:
        MODELS.mkdir(parents=True,exist_ok=True)
    for name,(repo,asset,sha) in WEIGHTS.items():
        dest=trait_folder()/asset if repo==TAG_REPO else MODELS/name
        if check or dest.exists():
            verify(dest,sha)
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        rev={SAM_REPO:SAM_REVISION,TAG_REPO:TAG_REVISION}.get(repo,"main")
        with TemporaryDirectory(dir=dest.parent) as tmp:
            saved=Path(tmp)/dest.name
            with urlopen(f"https://huggingface.co/{repo}/resolve/{rev}/{asset}",timeout=90) as remote:
                with saved.open("wb") as local:
                    shutil.copyfileobj(remote,local)
            verify(saved,sha)
            saved.rename(dest)
    if not check:
        subprocess.run(["uv","pip","install","--python",sys.executable,"--target",ORT,"--no-deps",*PACKAGES],
                       check=True)
        subprocess.run(["uv","pip","install","--python",sys.executable,"--no-deps","timm==1.0.32"],
                       check=True)
    sys.path.insert(0,str(ORT))
    from timm import create_model
    if not callable(create_model):
        raise RuntimeError("Missing local model loader")
    from anime_face_detector._landmark import load_landmark_model
    import onnxruntime
    if not callable(load_landmark_model) or "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        raise RuntimeError("Missing CUDA runtime for pose estimation")
    print("Structure models verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Check existing files offline")
    main(parser.parse_args().check)
