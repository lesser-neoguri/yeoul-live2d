# Yeoul Live2D handoff for Claude Code and other local agents

Read [AGENTS.md](AGENTS.md) for the original Yeoul demo. This handoff covers the generic portrait generator, Studio 52. Explain changes to the owner in Korean. Windows x64 is the tested host. Use repository-relative paths. The developer's drive layout, model cache, job history and browser session are not portable.

## Start here

1. Read [Windows / RTX 5080](docs/RTX-5080.md), [experiment history](docs/HISTORY.md) and [the measured regression data](docs/validation-51.json). The Git tag v5.0.0 marks the earlier demo. Studio's `creatorVersion` and the hair rig version are independent of the npm package version.
2. Check `git status -sb`, `git rev-parse HEAD`, `node -v`, `uv --version`, `nvidia-smi`. Use Node 22 and Python 3.12. For a prepared clone run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\setup-5080.ps1 -CheckOnly`. The normal setup downloads dependencies and runs npm ci. Use it in a fresh clone.
3. For an existing model, open `AutoAvatar.model3.json` with all files it references. For a new input use `Yeoul5080.cmd` or the CLI below. `npm start` serves the original demo and creator. The web demo in `web/rig.js` does not export the generic MOC. `npm run art` rewrites source layers and is not part of this smoke test.

```powershell
$py = '.\.local\seethrough-venv\Scripts\python.exe'
if (-not $env:SEETHROUGH_MODELS) { $env:SEETHROUGH_MODELS = (Resolve-Path .\.local\models\see-through).Path }
$out = '.local/check-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $py -B -u tools/auto-avatar.py art/yeoul.png --output $out --rig portrait --resolution 1024 --seed 42 --low-vram --no-repair --no-redraw
if ($LASTEXITCODE) { throw 'Inspect the last completed stage before retrying' }
& $py -B tools/preview-live2d.py --model "$out/portrait-rig/AutoAvatar.model3.json" --output "$out/full.mp4" --full-body
```

The smoke test deliberately exercises the minimum portrait path. Optional Qwen repair, H3 and Anima, WD tagging, DWPose, SAM, DINO, BEN3 and part super-resolution require additional local assets. Follow [the setup notes](docs/LOCAL-AUTOMATION.md). Report disabled stages explicitly. Blackwell tests used an RTX PRO 6000 with an allocator cap for the two diffusion processes. Never report those results as a physical 5080 benchmark.

## Where behavior lives

| Symptom | First files to inspect | Evidence to inspect |
| --- | --- | --- |
| Wrong job, stale UI, retry lost settings | `web/create.js`, `tools/studio-api.cjs`, `tools/studio-port.cjs`, `tools/studio-upgrade.py` | `.local/studio/jobs/<id>/job.json` and `worker.log`, server's `/api/studio/status` |
| GPU memory spike | `tools/auto-avatar.py`, `tools/portrait_split.py`, `tools/portrait_review.py` | `low_vram` in `run.json`, stage peaks, first exception in log |
| A false cut, missing cloth or accessory | `tools/prepare-portrait.py`, `portrait_repair.py`, `portrait_traits.py`, `portrait_outfit.py` under `tools` | `repair/report.json`, masks, dressed image, `portrait.psd` and `portrait/src_img.png` |
| Head drift or skin showing through hair | `tools/portrait_structure.py`, `native/portrait_surface.py`, `native/portrait_hairline.py`, `native/portrait_fringe.py` | `structure/fit.json` if available, `rig.json`, `hair-checks.json` |
| Straps, ribbons, wisps, duplicated sleeves | `native/portrait_straps.py`, `portrait_occlusion.py`, `portrait_pose.py`, `portrait_hem.py`, `portrait_ink.py` under `native` | PSD versus neutral and moving frames. Check the owning deformer, alpha and draw order separately. |
| Mesh inversion, physics, expressions | `native/auto_export.py`, `native/calibrate_motion.py`, `native/validate_auto.py`, `tools/portrait_expressions_fit.py` | `portrait-rig/geometry-checks.json`, `motion-checks.json`, `expressions.json` |
| Preview differs from the archive | `tools/preview-live2d.py`, `tools/portrait_cuda.py`, `tools/studio-pack.py` | Verify MOC, texture, motion and physics hashes in the exact model directory being used. |

## Preserve these invariants

- Use GPU 0 only by default. Run one inference job at a time. Do not stop someone else's worker or replace their output. The low-memory option separates layer and depth inference and propagates to retries. It does not bound VRAM for optional generators.
- Keep the source plate immutable. Keep coordinates registered. Only use reconstructed paint behind a confirmed occluder. Unknown WD scores, missing views or conflicting evidence keep the warning. Do not accept an unmatched mask to improve a success counter.
- Make decisions from image data and relative measurements. Never check character names, source hashes or batch IDs to select a fix. Maintain the difference between source-image sides and anatomical parameters. Preserve stationary roots, hair texture and visible thin lines.
- Verify stored-PSD upgrades and new generation separately. Full-frame clipping, detached fragments, mesh flips and cosmetic overlaps are different failures. A clean geometry report cannot prove visual quality.
- Keep private inputs, credentials, model weights, full job reports and local binary dependencies out of Git. No changes to an installed See-through checkout are needed.

## Before handing off

```powershell
$py = '.\.local\seethrough-venv\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path native).Path + ';' + (Resolve-Path tools).Path
& $py -B -m unittest discover -s native -p 'test_*.py'
& $py -B -m unittest discover -s tools -p 'test_*.py'
npm test
& $py -B native/validate.py .venv/psm.dll
git diff --check
```

Inspect a neutral frame, both turn extremes, blinks, a diagonal movement and a full-body view. Record input identity without personal paths, seed, resolution, model revisions, optional stages, failed attempts and final metrics in [HISTORY.md](docs/HISTORY.md). For the archived 51 set the regression targets are Cargo's strap, Rose's wisp and absent ornaments, and Lace's sleeve ribbons. Those source artworks are private. Use the bundled Yeoul illustration for a clean checkout.
