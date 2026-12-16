"""Compare two locally generated preview movies without changing their framing."""
from pathlib import Path
import subprocess
import sys

from live2d_video import default_ffmpeg


def compare(before, after, output):
    font = Path("C:/Windows/Fonts/malgunbd.ttf")
    panels = []
    for i,(label,color) in enumerate((("이전 모델","775f69"),("새 모델","ab3c5e"))):
        panels.append(f"[{i}:v]fps=30,scale=720:800:force_original_aspect_ratio=decrease,"
                      "pad=720:872:(ow-iw)/2:72+(800-ih)/2:color=0xfffaf6,setsar=1,"
                      f"drawbox=x=0:y=68:w=720:h=4:color=0x{color}:t=fill,"
                      f"drawtext=fontfile={font.name}:text='{label}':fontsize=28:fontcolor=0x{color}:"
                      f"x=(w-text_w)/2:y=(68-text_h)/2[p{i}]")
    panels.append("[p0][p1]hstack=inputs=2:shortest=1[v]")
    subprocess.run([default_ffmpeg(),"-hide_banner","-loglevel","error","-n",
                    "-i",before,"-i",after,"-filter_complex",";".join(panels),
                    "-map","[v]","-an","-c:v","libx264","-threads","3","-crf","16",
                    "-pix_fmt","yuv420p","-movflags","+faststart",output],cwd=font.parent,check=True)


if __name__=="__main__":
    compare(*(Path(x).resolve() for x in sys.argv[1:]))
