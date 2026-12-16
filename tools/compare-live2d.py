"""Render two actual Yeoul .moc3 files from identical scripted inputs.

Purism Core evaluates the geometry. This preview uses a fixed-step pendulum
approximation of each model's physics3 file. VTube Studio playback may differ.
Run with the project's Python, Node, npm dependencies, Purism Core and FFmpeg.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

from live2d_video import LOCAL, ROOT, capture, default_ffmpeg, envelope, node_exe

FPS, SECONDS = 30, 21
REPLAY_START, REPLAY_END = int(15.5*FPS), int(17.5*FPS)
WORK = LOCAL / "compare"


def inputs(t):
    """One timeline in Cubism's parameter axes, shared by both models."""
    def pulse(a, b, c, d):
        return envelope(t, [(a, 0), (b, 1), (c, 1), (d, 0)])

    look = envelope(t, [(0, 0), (.54, 0), (.77, -.95), (1.23, -.95), (1.54, .93),
                        (2.1, .93), (2.43, 0)])

    blink = envelope(t, [(2.55, 1), (2.86, .19), (2.95, .19), (3.05, 0), (3.17, 0),
                         (3.39, 1), (3.51, 1), (3.61, 0), (3.67, 0), (3.81, 1)])
    wink = pulse(4., 4.21, 4.73, 5.04)
    happy = pulse(16.85, 17.35, 17.86, 18.49)
    brow = .78*pulse(.64, .92, 1.75, 2.28) + .52*happy
    mouth = .30*wink + .68*happy
    form = .87*wink + happy
    # Vowel approximations use only the two standard channels.
    for i, (amount, shape) in enumerate([(.95, .08), (.33, .95), (.48, -1.), (.65, .66), (.86, -.91)]):
        start = 5.23 + .73*i
        weight = pulse(start, start+.17, start+.46, start+.72)
        mouth += amount*weight
        form += shape*weight
    turn = [(11.31, 0), (11.95, -30), (12.59, -30), (13.31, 30), (14., 30),
            (14.45, -23), (15.29, -23), (15.73, 13), (16.63, 0)]
    yaw = envelope(t, turn)
    pitch = envelope(t, [(9., 0), (9.52, 20), (9.88, 20), (10.51, -19),
                         (10.81, -19), (11.23, 0), (12.06, 5), (12.65, 5),
                         (13.44, -7), (14.14, -7), (14.89, 4), (16.7, 0)])
    roll = envelope(t, [(11.4, 0), (12.14, -9), (12.66, -9), (13.48, 11), (14.18, 11),
                        (14.59, -17), (15.39, -17), (15.86, 9), (16.69, 0)]) + 6*wink - 5*happy
    look += (envelope(t+.14, turn)-.72*yaw)/35
    close = max(happy, pulse(10.22, 10.32, 10.37, 10.51), pulse(15.55,15.65,15.71,15.84))
    values = dict(AngleX=yaw, AngleY=pitch, AngleZ=roll, BodyAngleX=envelope(t-.15, turn)/6.,
                  BodyAngleZ=.2*roll, Breath=.35-.35*math.cos(t*1.59), EyeBallX=look,
                  EyeBallY=.57*pulse(.6, .87, 1.07, 1.48) + pitch/55,
                  EyeLOpen=blink*(1-close)*(1-wink), EyeROpen=blink*(1-close),
                  BrowLY=brow+.56*wink, BrowRY=brow, Cheek=.62*happy+.42*wink,
                  MouthOpenY=mouth, MouthForm=form, EarTwitch=.56*wink-.65*happy)
    return {"Param"+k: v for k, v in values.items()}


def source_tick(frame):
    """At 15.5s replay the 14–15s turn at half speed, retaining all 60 Hz samples."""
    if frame < REPLAY_START:
        return frame*2
    if frame < REPLAY_END:
        return 14*60 + frame-REPLAY_START
    return (frame-REPLAY_END+REPLAY_START)*2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left",type=Path,default=ROOT/"Yeoul/Yeoul.model3.json")
    parser.add_argument("--right",type=Path,default=LOCAL/"regen/final/YeoulAuto.model3.json")
    parser.add_argument("--lib",type=Path,default=ROOT/".venv/psm.dll")
    parser.add_argument("--output",type=Path,default=ROOT/"Yeoul-Auto-Comparison.mp4")
    parser.add_argument("--preview",action="store_true",help="Render selected stills only")
    parser.add_argument("--ffmpeg",default=default_ffmpeg())
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.preview:
        if output.exists():
            parser.error(f"Output already exists: {output}")
        if not args.ffmpeg:
            parser.error("Pass --ffmpeg or install FFmpeg")
    WORK.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        temp = Path(folder)
        frames = ([3,29,86,134,166,206,287,358,402,434,477,493,508,586] if args.preview
                  else list(range(SECONDS*FPS)))
        for tag,manifest in [('left',args.left),('right',args.right)]:
            capture(args.lib,manifest.resolve(),temp/tag,map(source_tick,frames),inputs)
        info = dict(fps=FPS,seconds=SECONDS,frames=frames,preview=args.preview,
                    replayStart=REPLAY_START,replayEnd=REPLAY_END,
                    output=str(output), ffmpeg=str(args.ffmpeg))
        (temp/"info.json").write_text(json.dumps(info),encoding="utf-8")
        subprocess.run([node_exe(),str(Path(__file__).with_suffix(".cjs")),
                        str(temp)],check=True)


if __name__=="__main__":
    main()
