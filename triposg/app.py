#!/usr/bin/env python3
"""TripoSG image-to-3D service (shape only — no textures).

Runtime basis: the proven October lane at ~/sitka-distill/gen3d/
(driver run_triposg.py; diso DiffMC built for sm_110 in the lane venv;
BRIA RMBG-1.4 foreground prep already local). Weights:
~/models/TripoSG (hash-gated download). MIT license.
"""
import base64, io, json, os, subprocess, sys, threading, time, uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

HOME = Path.home()
G3 = HOME / "sitka-distill/gen3d"
OUT = HOME / "gen3d-studio/outputs/triposg"
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW_SCRIPT = HOME / "gen3d-studio/render_preview.py"

for p in [G3 / "src/triposg", G3 / "src/triposg/scripts"]:
    sys.path.insert(0, str(p))

app = FastAPI(title="TripoSG image-to-3D")
_pipe = None
_rmbg = None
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


def _load():
    global _pipe, _rmbg, _load_s
    if _pipe is not None:
        return
    _free_comfy()
    t0 = time.time()
    print("[load] triposg pipeline", flush=True)
    import torch
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline
    from briarmbg import BriaRMBG
    rmbg = BriaRMBG.from_pretrained(str(G3 / "firstlight/rmbg-1.4")).to("cuda")
    rmbg.eval()
    pipe = TripoSGPipeline.from_pretrained(str(HOME / "models/TripoSG")).to("cuda", torch.float16)
    _rmbg, _pipe = rmbg, pipe
    _load_s = round(time.time() - t0, 1)
    print(f"[load] triposg ready in {_load_s}s", flush=True)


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
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from image_process import prepare_image
    job = _jobs[jid]
    try:
        job["status"] = "loading"
        _load()
        job["load_s"] = _load_s
        raw = base64.b64decode(req.image_b64)
        src_path = OUT / f"{jid}-input.png"
        Image.open(io.BytesIO(raw)).convert("RGB").save(src_path)
        job["status"] = "generating"
        t1 = time.time()
        img = prepare_image(str(src_path), bg_color=np.array([1.0, 1.0, 1.0]),
                            rmbg_net=_rmbg)
        with torch.no_grad():
            outputs = _pipe(
                image=img,
                generator=torch.Generator(device=_pipe.device).manual_seed(req.seed),
                num_inference_steps=req.steps,
                guidance_scale=req.guidance_scale,
            ).samples[0]
        mesh = trimesh.Trimesh(outputs[0].astype(np.float32),
                               np.ascontiguousarray(outputs[1]))
        glb_path = OUT / f"{jid}.glb"
        mesh.export(str(glb_path))
        job["gen_s"] = round(time.time() - t1, 1)
        job["faces"] = int(len(mesh.faces))
        job["verts"] = int(len(mesh.vertices))
        job["status"] = "rendering"
        png_path = OUT / f"{jid}.png"
        job["preview_s"] = _preview(glb_path, png_path)
        job["file"] = glb_path.name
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
    guidance_scale: float = 7.0


@app.get("/health")
def health():
    return {"model": "TripoSG", "loaded": _pipe is not None, "load_s": _load_s,
            "queued": len(_queue), "jobs": len(_jobs), "textures": False}


@app.post("/generate")
def generate(req: GenReq):
    global _worker_started
    jid = uuid.uuid4().hex[:12]
    _jobs[jid] = {"status": "queued", "seed": req.seed, "steps": req.steps}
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
<title>TripoSG on Thor</title>
<style>body{font-family:system-ui;background:#101418;color:#e8ecef;max-width:640px;margin:2em auto;padding:0 1em}
button{background:#e8833a;border:0;padding:.7em 1.4em;border-radius:8px;font-size:1em;cursor:pointer}
img{max-width:100%}pre{background:#1a2129;padding:1em;border-radius:8px;overflow:auto}</style>
<h1>TripoSG — photo to 3D (shape only)</h1>
<p>Upload a photo of one whole object; get a GLB mesh back in ~1 minute.
TripoSG makes <b>geometry only — no textures</b>. For textured models use
Hunyuan3D-2.1 on port 8215.</p>
<input type=file id=f accept="image/*"><br><br>
<button onclick=go()>Generate 3D model</button>
<p id=st></p><div id=out></div>
<h2>API</h2><pre>curl -X POST http://thor.local:8216/generate -H 'Content-Type: application/json' \\
  -d '{"image_b64":"&lt;base64&gt;","seed":42}'
curl http://thor.local:8216/jobs/JOB_ID
curl -O http://thor.local:8216/outputs/JOB_ID.glb</pre>
<script>
async function go(){const f=document.getElementById('f').files[0];if(!f)return;
const st=document.getElementById('st');st.textContent='Uploading…';
const b64=await new Promise(r=>{const fr=new FileReader();fr.onload=()=>r(fr.result.split(',')[1]);fr.readAsDataURL(f)});
const res=await fetch('/generate',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({image_b64:b64})});
const j=await res.json();st.textContent='Job '+j.job_id+' queued…';
const iv=setInterval(async()=>{const s=await(await fetch('/jobs/'+j.job_id)).json();
st.textContent='Status: '+s.status+(s.gen_s?' gen '+s.gen_s+'s':'');
if(s.status==='done'){clearInterval(iv);
document.getElementById('out').innerHTML='<img src="/outputs/'+s.preview+'"><br><a href="/outputs/'+s.file+'">Download GLB</a> ('+s.faces+' faces)'}
if(s.status==='failed'){clearInterval(iv);st.textContent='Failed: '+s.error}},3000)}
</script>"""
