#!/usr/bin/env python3
"""Hunyuan3D-2.1 image-to-3D service (shape + optional PBR paint).

Runtime basis: the proven October lane at ~/sitka-distill/gen3d/
(venv with transformers==4.46.3 + diffusers==0.31.0 pins, compiled
custom_rasterizer for sm_110, drivers run_hy21_shape.py /
run_hy21_paint_fixed.py). This service imports the same pipeline
classes with the same shims instead of shelling out to the drivers:

- BackgroundRemover (u2net hard mask) — the only input treatment that
  produced a building in the lane's four-run diagnosis; raw/BRIA-soft
  alpha degenerated to slab pairs.
- bpy stub + Blender-subprocess OBJ->GLB conversion (no bpy wheel for
  Python 3.12; bpy is used upstream only by convert_obj_to_glb).
- trimesh simplify_quadric_decimation positional-arg compat shim.
- snapshot_download redirected to the local weights dir.

Weights: ~/models/Hunyuan3D-2.1 (hash-gated download), DINO conditioner
at ~/models/dinov2-giant-local, RealESRGAN ckpt in hy3dpaint/ckpt.
"""
import base64, io, json, os, subprocess, sys, threading, time, types, uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

HOME = Path.home()
G3 = HOME / "sitka-distill/gen3d"
SRC_TREE = G3 / "hy21-buildtest/src"
MODEL_ROOT = HOME / "models/Hunyuan3D-2.1"
OUT = HOME / "gen3d-studio/outputs/hunyuan"
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW_SCRIPT = HOME / "gen3d-studio/render_preview.py"

sys.modules.setdefault("bpy", types.ModuleType("bpy"))
for p in [SRC_TREE / "hy3dshape", SRC_TREE / "hy3dpaint", SRC_TREE,
          SRC_TREE / "hy3dpaint/custom_rasterizer"]:
    sys.path.insert(0, str(p))
os.chdir(SRC_TREE)

try:
    from torchvision_fix import apply_fix
    apply_fix()
except Exception as e:
    print("torchvision_fix skipped:", e, flush=True)

import huggingface_hub
_orig_sd = huggingface_hub.snapshot_download
def _local_sd(repo_id=None, **kw):
    if repo_id and "Hunyuan3D-2.1" in str(repo_id):
        return str(MODEL_ROOT)
    return _orig_sd(repo_id=repo_id, **kw)
huggingface_hub.snapshot_download = _local_sd

import trimesh as _tm
_orig_sqd = _tm.Trimesh.simplify_quadric_decimation
def _sqd_compat(self, *args, **kwargs):
    if args and isinstance(args[0], (int, float)) and args[0] > 1 \
            and "face_count" not in kwargs and "percent" not in kwargs:
        return _orig_sqd(self, face_count=int(args[0]), **kwargs)
    return _orig_sqd(self, *args, **kwargs)
_tm.Trimesh.simplify_quadric_decimation = _sqd_compat

_BLENDER_SCRIPT = """
import bpy, sys
argv = sys.argv[sys.argv.index("--") + 1:]
obj_path, glb_path = argv[0], argv[1]
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
bpy.ops.wm.obj_import(filepath=obj_path)
bpy.ops.object.select_all(action="DESELECT")
for obj in bpy.context.scene.objects:
    if obj.type == "MESH":
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
bpy.ops.object.shade_smooth()
bpy.ops.export_scene.gltf(filepath=glb_path, use_active_scene=True)
print("CONVERT_OK", glb_path)
"""

def _convert_obj_to_glb(obj_path, glb_path, shade_type="SMOOTH",
                        auto_smooth_angle=60, merge_vertices=False):
    import tempfile
    if shade_type != "SMOOTH" or merge_vertices:
        print(f"convert shim: unsupported options shade={shade_type} merge={merge_vertices}", flush=True)
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(_BLENDER_SCRIPT)
        script = f.name
    try:
        r = subprocess.run(
            ["/usr/bin/blender", "-b", "--factory-startup", "--python", script,
             "--", obj_path, glb_path],
            capture_output=True, text=True, timeout=900)
        ok = r.returncode == 0 and os.path.exists(glb_path)
        print(f"convert shim: rc={r.returncode} ok={ok}", flush=True)
        return ok
    finally:
        os.unlink(script)

import textureGenPipeline as _tgp
_tgp.convert_obj_to_glb = _convert_obj_to_glb

app = FastAPI(title="Hunyuan3D-2.1 image-to-3D")
_shape = None
_paint = None
_load_s = None
_jobs = {}
_queue = []
_lock = threading.Lock()
_worker_started = False


def _free_comfy():
    try:
        import urllib.request
        req = urllib.request.Request(
            "http://127.0.0.1:8188/free",
            data=b'{"unload_models":true,"free_memory":true}',
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
        print("[mem] comfyui freed", flush=True)
    except Exception as e:
        print("[mem] comfy free skipped:", e, flush=True)


def _load_shape():
    global _shape, _load_s
    if _shape is not None:
        return
    _free_comfy()
    t0 = time.time()
    print("[load] shape pipeline", flush=True)
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dshape.rembg import BackgroundRemover
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(str(MODEL_ROOT))
    _shape = (pipe, BackgroundRemover())
    _load_s = round(time.time() - t0, 1)
    print(f"[load] shape ready in {_load_s}s", flush=True)


def _load_paint():
    global _paint
    if _paint is not None:
        return
    _free_comfy()
    t0 = time.time()
    print("[load] paint pipeline", flush=True)
    from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
    conf = Hunyuan3DPaintConfig(6, 512)
    conf.realesrgan_ckpt_path = str(SRC_TREE / "hy3dpaint/ckpt/RealESRGAN_x4plus.pth")
    conf.multiview_cfg_path = str(SRC_TREE / "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
    conf.custom_pipeline = str(SRC_TREE / "hy3dpaint/hunyuanpaintpbr")
    conf.multiview_pretrained_path = str(MODEL_ROOT)
    conf.dino_ckpt_path = str(HOME / "models/dinov2-giant-local")
    _paint = Hunyuan3DPaintPipeline(conf)
    print(f"[load] paint ready in {time.time()-t0:.1f}s", flush=True)


def _preview(glb_path, png_path):
    t0 = time.time()
    r = subprocess.run(
        ["/usr/bin/blender", "-b", "-noaudio", "--python", str(PREVIEW_SCRIPT),
         "--", str(glb_path), str(png_path)],
        capture_output=True, text=True, timeout=900)
    ok = r.returncode == 0 and Path(png_path).exists()
    if not ok:
        print("[preview] failed rc=", r.returncode, r.stdout[-500:], r.stderr[-500:], flush=True)
    return round(time.time() - t0, 1) if ok else None


def run_job(jid, req):
    import torch
    from PIL import Image
    job = _jobs[jid]
    try:
        job["status"] = "loading"
        _load_shape()
        pipe, remover = _shape
        job["load_s"] = _load_s
        raw = base64.b64decode(req.image_b64)
        src_path = OUT / f"{jid}-input.png"
        Image.open(io.BytesIO(raw)).convert("RGB").save(src_path)
        job["status"] = "generating"
        t1 = time.time()
        image = remover(Image.open(src_path).convert("RGB"))
        mesh = pipe(
            image=image,
            num_inference_steps=req.steps,
            guidance_scale=req.guidance_scale,
            octree_resolution=req.octree_resolution,
            generator=torch.Generator(device="cuda").manual_seed(req.seed),
        )[0]
        glb_path = OUT / f"{jid}.glb"
        mesh.export(str(glb_path))
        job["shape_s"] = round(time.time() - t1, 1)
        job["faces"] = int(len(mesh.faces))
        job["verts"] = int(len(mesh.vertices))
        final = glb_path
        if req.paint:
            job["status"] = "painting"
            t2 = time.time()
            _load_paint()
            painted = OUT / f"{jid}-painted.glb"
            _paint(mesh_path=str(glb_path), image_path=str(src_path),
                   output_mesh_path=str(painted))
            if not painted.exists():
                raise RuntimeError("paint pipeline produced no GLB")
            job["paint_s"] = round(time.time() - t2, 1)
            final = painted
        job["status"] = "rendering"
        png_path = OUT / f"{jid}.png"
        job["preview_s"] = _preview(final, png_path)
        check = _tm.load(str(final))
        job["glb_faces"] = int(len(check.faces)) if hasattr(check, "faces") else None
        job["file"] = final.name
        job["preview"] = png_path.name if png_path.exists() else None
        job["status"] = "done"
    except Exception as e:
        import traceback
        traceback.print_exc()
        job["status"] = "failed"
        job["error"] = f"{type(e).__name__}: {e}"[:500]
    (OUT / f"{jid}.json").write_text(json.dumps(job, indent=1))


def worker():
    while True:
        with _lock:
            item = _queue.pop(0) if _queue else None
        if item is None:
            time.sleep(0.5)
            continue
        run_job(*item)


class GenReq(BaseModel):
    image_b64: str
    seed: int = 42
    steps: int = 50
    guidance_scale: float = 7.5
    octree_resolution: int = 384
    paint: bool = False


@app.get("/health")
def health():
    return {"model": "Hunyuan3D-2.1", "shape_loaded": _shape is not None,
            "paint_loaded": _paint is not None, "load_s": _load_s,
            "queued": len(_queue), "jobs": len(_jobs)}


@app.post("/generate")
def generate(req: GenReq):
    global _worker_started
    jid = uuid.uuid4().hex[:12]
    _jobs[jid] = {"status": "queued", "seed": req.seed, "steps": req.steps,
                  "paint": req.paint}
    with _lock:
        _queue.append((jid, req))
        if not _worker_started:
            threading.Thread(target=worker, daemon=True, name="worker").start()
            _worker_started = True
    return {"job_id": jid, "status": "queued"}


@app.get("/jobs/{jid}")
def job_status(jid: str):
    job = _jobs.get(jid)
    if job is None:
        f = OUT / f"{jid}.json"
        if f.exists():
            return json.loads(f.read_text())
        return JSONResponse({"error": "unknown job"}, status_code=404)
    return job


@app.get("/outputs/{name}")
def output(name: str):
    p = (OUT / name).resolve()
    if OUT.resolve() not in p.parents or not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Hunyuan3D-2.1 on Thor</title>
<style>body{font-family:system-ui;background:#101418;color:#e8ecef;max-width:640px;margin:2em auto;padding:0 1em}
button{background:#e8833a;border:0;padding:.7em 1.4em;border-radius:8px;font-size:1em;cursor:pointer}
img{max-width:100%}pre{background:#1a2129;padding:1em;border-radius:8px;overflow:auto}</style>
<h1>Hunyuan3D-2.1 — photo to 3D</h1>
<p>Upload a photo of one whole object; get a GLB mesh back. Shape takes
~2 minutes; PBR paint adds ~2 more. Whole subject in frame works best.</p>
<input type=file id=f accept="image/*"><br><br>
<label><input type=checkbox id=paint> PBR paint (textures)</label><br><br>
<button onclick=go()>Generate 3D model</button>
<p id=st></p><div id=out></div>
<h2>API</h2><pre>curl -X POST http://thor.local:8215/generate -H 'Content-Type: application/json' \\
  -d '{"image_b64":"&lt;base64&gt;","seed":42,"paint":true}'
curl http://thor.local:8215/jobs/JOB_ID
curl -O http://thor.local:8215/outputs/JOB_ID.glb</pre>
<script>
async function go(){const f=document.getElementById('f').files[0];if(!f)return;
const st=document.getElementById('st');st.textContent='Uploading…';
const b64=await new Promise(r=>{const fr=new FileReader();fr.onload=()=>r(fr.result.split(',')[1]);fr.readAsDataURL(f)});
const res=await fetch('/generate',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({image_b64:b64,paint:document.getElementById('paint').checked})});
const j=await res.json();st.textContent='Job '+j.job_id+' queued…';
const iv=setInterval(async()=>{const s=await(await fetch('/jobs/'+j.job_id)).json();
st.textContent='Status: '+s.status+(s.shape_s?' shape '+s.shape_s+'s':'')+(s.paint_s?' paint '+s.paint_s+'s':'');
if(s.status==='done'){clearInterval(iv);
document.getElementById('out').innerHTML='<img src="/outputs/'+s.preview+'"><br><a href="/outputs/'+s.file+'">Download GLB</a> ('+s.faces+' faces)'}
if(s.status==='failed'){clearInterval(iv);st.textContent='Failed: '+s.error}},3000)}
</script>"""
