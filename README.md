# gen3d-thor — diffusion image-to-3D on the Jetson AGX Thor

Photo in, GLB out, from any device on the LAN. Two engines, hosted as
systemd services on the Thor (aarch64, sm_110, 122 GB unified RAM):

| Service | Port | Engine | Output |
|---|---|---|---|
| `gen3d-hunyuan` | 8215 | Hunyuan3D-2.1 (Tencent) | mesh + optional PBR textures |
| `gen3d-triposg` | 8216 | TripoSG (VAST-AI, MIT) | mesh only, no textures |

```bash
curl -X POST http://thor.local:8215/generate -H 'Content-Type: application/json' \
  -d '{"image_b64":"<base64>","seed":42,"paint":true}'
curl http://thor.local:8215/jobs/JOB_ID
curl -O http://thor.local:8215/outputs/JOB_ID.glb
```

Each service root (`http://thor.local:8215/`, `:8216/`) is a phone-friendly
upload page with the same API documented. Jobs are FIFO, one at a time;
models load lazily on first job. Every job also renders a preview PNG
(Blender Cycles, GPU) next to the GLB.

## Process record

### The October lane did the hard parts

This stack stands on `~/sitka-distill/gen3d/` (2026-10-25/26), which ran
Hunyuan3D-2.0 for an 18-asset judged batch and first-lit TripoSG,
TripoSR and Hunyuan3D-2.1 shape+paint. Findings carried forward:

- **Version pins are load-bearing:** `transformers==4.46.3` +
  `diffusers==0.31.0`. transformers 5.x renamed DINOv2 modules and the
  Hunyuan checkpoint state dict no longer matches. The lane venv
  (`~/sitka-distill/gen3d/.venv`) is a sibling venv with a `.pth` overlay
  onto the fleet torch venv, so the shared stack is never mutated. Both
  services run that venv's python.
- **`custom_rasterizer` compiles for sm_110** (~60 s, stock setup.py,
  `TORCH_CUDA_ARCH_LIST=11.0`, nvcc 13.2). The DifferentiableRenderer
  mesh painter needs only `pybind11` added (6.5 s build). Earlier Orin
  failures were a 3 GiB bench memory cap, not the code.
- **Hunyuan3D-2.1 shape is input-sensitive:** in a four-run diagnosis,
  raw photos and BRIA soft alpha degenerated to extruded slab pairs;
  only the engine's own `BackgroundRemover` (u2net hard mask) produced a
  building. The service therefore always runs BackgroundRemover first.
  Whole subject in frame is the batch's law — fragments produce fragment
  geometry.
- **Paint shims (upstream tree untouched):** `hy3dpaint` imports `bpy`
  at top level; no bpy wheel exists for Python 3.12, and bpy is used
  only by the final OBJ→GLB conversion. The service stubs `bpy` and
  performs that conversion in system Blender via subprocess. A second
  shim translates trimesh's `simplify_quadric_decimation` positional
  arg (old face_count-first signature) to `face_count=`.
  `snapshot_download` is redirected to the local weights dir.
- **Paint dependencies:** the paint UNet's DINO conditioner is
  `facebook/dinov2-giant` (4.55 GB, sha256-gated) and super-resolution
  needs `RealESRGAN_x4plus.pth` (67 MB; no official sha256 is published
  for the v0.1.0 release asset — size-gated and admitted by load test,
  measured hash recorded in its receipt).
- **TripoSG:** repo-local pipeline (checkpoint written against diffusers
  0.30.3; 0.31.0 drives it). `diso` (DiffMC) builds from sdist on this
  box with `--no-build-isolation --no-deps` + `Torch_DIR` pointed at the
  overlay torch — uv's isolated build env cannot see the `.pth`-overlay
  torch. BRIA RMBG-1.4 does foreground prep.
- **Preview render trap:** this distro Blender 4.0.2 is built without
  OpenImageDenoiser and Cycles denoising defaults on — renders abort to
  black. `scene.cycles.use_denoising = False` fixes it
  (`render_preview.py`, adapted from the lane's turntable script).

### Downloads

Weights are fetched serially, single-stream, hash-gated (sha256 from the
HF API LFS oids), quarantined until the hash matches, with a receipt
JSON beside each admitted file and a waste ledger for discarded bytes.
Order: Hunyuan3D-2.1 (14.91 GB), TripoSG (7.95 GB), then paint deps
(dinov2-giant, RealESRGAN). No `.part` file is ever loaded.

### Memory posture

The Thor's 122 GB is shared with the coder LLM, Wan video, a 30B VLM
and ComfyUI. Services free ComfyUI (`POST :8188/free`) before cold model
loads, load lazily, and run one job at a time. Resident footprints and
measured timings are recorded below as they are measured.

### Measured results

Proof image for every row: the FLUX.1-dev Sitka fishing-boat sample
(`thor-sample-flux_00001_.png`), seed 4242, 50 steps unless noted.
GLB figures verified with trimesh on the downloaded artifact.

| Engine | Load | Generate | Output |
|---|---|---|---|
| Hunyuan3D-2.1 shape | 130.1 s cold (62.4 s warm) | 112.3 s shape + 6.5 s preview | GLB 9.36 MB, 259,714 verts, 520,224 faces, watertight |
| Hunyuan3D-2.1 paint (PBR) | 112.9 s paint pipeline (warm) | 112.3 s shape + 316.2 s paint + 3.1 s preview | GLB 6.41 MB, 33,318 verts, 40,000 faces, PBRMaterial with 2048×2048 baseColor + metallicRoughness maps, UVs present |
| TripoSG shape | 46.5 s | 29.4 s gen + 4.5 s preview | GLB 18.8 MB, 522,655 verts, 1,044,542 faces, shape only (no textures) |

Shape proof job `ca02c1152717` (2026-12-16 00:06 AKST): preview shows
a recognizable fishing boat — hull, cabin, mast, rigging — from the
single input photo. Paint proof job `5786a0e34739` (01:14 AKST):
red hull, blue stripe, tan cabin — texture matches the source photo's
palette. TripoSG proof job `685e976edc31` (01:16 AKST): cleanest hull
of the three, small fin artifact under the stern.

Resident footprints (RSS): TripoSG loaded ≈ 9.0 GB; Hunyuan service
peak 32.3 GB with shape+paint resident (systemd memory peak), ~0.8 GB
idle before first load. Both services lazy-load and answer `/health`
from the LAN address.

Process notes from the proof runs:

- The shape service's first cold load fetched the rembg
  `bria-rmbg-2.0.onnx` model at runtime (~20 s of the 130.1 s load);
  subsequent loads skip it.
- TripoSG's first proof attempt failed on a missing
  `rmbg-1.4/model.safetensors` (October lane stub). Fixed by a
  hash-gated fetch of briaai/RMBG-1.4 `model.safetensors`
  (sha256 46ef7fe4…100e87f) into the lane path.
- Proof monitoring lesson: a 10 s poll timeout is too tight while the
  paint pipeline holds the GIL; the monitor died while the job ran
  fine. Poll with 30 s timeouts and retries, and treat a dead monitor
  as a monitoring failure, not a job failure.
- Concurrency lesson: Hunyuan paint + a second engine loading pushed
  the Thor to 122/122 GB with NVRM out-of-memory errors. One heavy
  GPU job at a time; evict Wan (restart video-studio) before cold 3D
  loads when headroom is thin.

## Layout

- `hunyuan/app.py` — Hunyuan3D-2.1 service (:8215)
- `triposg/app.py` — TripoSG service (:8216)
- `render_preview.py` — Blender preview renderer (both services)
- `gen3d-hunyuan.service`, `gen3d-triposg.service` — systemd units
- `gen3d-deps-download.sh` — queued paint-dependency fetcher

Weights, outputs and the October lane itself stay on the Thor; this
repo carries code and the process record only.
