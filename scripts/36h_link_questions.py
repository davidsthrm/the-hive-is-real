"""Phase 4 step 3h: active-learning questions for the link model, on TRAIN sequences only (decisions 84, 85).

Run:  .venv/bin/python scripts/36h_link_questions.py --build            P1 tracks + stitching candidates of the train sequences
      .venv/bin/python scripts/36h_link_questions.py --serve            local web app: "same bee?" one candidate at a time
Input:  config/train_tracks_v1.json (default sequences), splits/split_v1.json (every sequence must be a train sequence),
        data/tracks/rec2123_seqNNN-NNN/y26s_l12_n40_s0__bytetrack_b1s__P1/ (made here if missing), data/raw/videos/
Output: data/archive/identity/links/AL_pool.csv          every candidate link of the chosen train sequences (features, no label)
        data/archive/identity/links/AL_answers.jsonl     David's answers, append-only (undo = a new line), with the question mode
        data/archive/identity/links/AL_candidates.csv    current labels in the format of 36f (read by 36f --train, grouped by sequence)
        All derived from frames or hand labels: data/, git-ignored. Clips are rendered in memory only.

What David sees: piece A (yellow ring, trail) until it ends, piece B (cyan ring, trail) from where it starts, in a
2x zoom of the board around the gap, looping in real time. He answers S same bee, D different bees (crossed, swapped,
a neighbour), H A went into the hive (different), F a flying bee is involved (a stay starts with the landing, so this is
not a link question: kept as a count of flying bees among the candidates, left out of the labels), U can't tell, Z undo. The model's own guess is never shown, so there
is nothing to agree with (acceptance bias, lecture S.49); the pieces themselves are tracker output, allowed in train
data only (S.46).

Which question comes next: the first 30 answers and ~15 % of all later ones are random candidates (unbiased base rate
and an honest check set); the rest is uncertainty sampling, the candidate whose p(same bee) is closest to 0.5 under a
link model refitted every 10 answers on all train labels (clicked train windows + answers so far). That asks where
the model learns most per answer (active learning, S.233-250).
"""
import argparse
import base64
import csv
import gzip
import json
import os
import subprocess
import sys
import threading
import webbrowser
from collections import defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tuersteher.linking import NAMES, LinkModel  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--build", action="store_true", help="tracks + candidate pool of the train sequences")
ap.add_argument("--serve", action="store_true", help="start the question web app")
ap.add_argument("--seqs", type=int, nargs="*", help="2123 train sequences (default: those of config/train_tracks_v1.json)")
ap.add_argument("--port", type=int, default=8767)
ap.add_argument("--random-share", type=float, default=0.15, help="share of random questions after the start (default 0.15)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--dir", type=Path, default=Path("data/archive/identity/links"), help="pool, answers and labels folder (tests: a scratch copy)")
ap.add_argument("--no-browser", action="store_true")
a = ap.parse_args()
if not (a.build or a.serve):
    ap.print_help()
    sys.exit(0)

PY = str(ROOT / ".venv/bin/python")
ENV = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TORCH_NUM_THREADS")}}
GATES = ["--relink-mode", "global", "--relink-gap-s", "2", "--relink-dist", "40", "--relink-overlap-s", "0.5", "--relink-speed", "0",
         "--relink-hive", "0"]                                       # the same gates as 36f, so the model sees the same candidates
P1_TRACK = ["--tracker", "bytetrack", "--buffer-s", "1", "--set", "track_high_thresh=0.6", "new_track_thresh=0.7", "match_thresh=0.7",
            "--tag", "P1"]
LINKS = a.dir if a.dir.is_absolute() else ROOT / a.dir
POOL, ANS, LAB = LINKS / "AL_pool.csv", LINKS / "AL_answers.jsonl", LINKS / "AL_candidates.csv"
VIDEOS = ROOT / "data/raw/videos"
SEQ_FRAMES, STEP, CTX, HALF, ZOOM = 1800, 3, 45, 110, 2            # every 3rd frame = 20 fps real time; 0.75 s context; 220 px crop
START_RANDOM, REFIT = 30, 10

reg = json.loads((ROOT / "config/train_tracks_v1.json").read_text())
train = set(json.loads((ROOT / "splits/split_v1.json").read_text())["blocks_rec2123"]["train"])
seqs = a.seqs or [c["seqs"][0] for c in reg["clips"]]
bad = [s for s in seqs if s not in train]
if bad:
    sys.exit(f"Stopped: sequences {bad} are not 2123 train sequences of split_v1 (questions only on train data)")


def tdir(s):
    return ROOT / f"data/archive/tracks/rec2123_seq{s:03d}-{s:03d}/y26s_l12_n40_s0__bytetrack_b1s__P1"


# ---------------------------------------------------------------- build
if a.build:
    LINKS.mkdir(parents=True, exist_ok=True)
    out = []
    for s in seqs:
        if not (tdir(s) / "tracks.csv.gz").exists():
            print(f"seq {s:03d}: tracking (P1)")
            subprocess.run([PY, "scripts/32_track.py", "--rec", "2123", "--seqs", str(s)] + P1_TRACK, cwd=ROOT, check=True,
                           capture_output=True, env=ENV)
        raw = LINKS / f"AL_seq{s:03d}_candidates_raw.csv"
        p = subprocess.run([PY, "scripts/33_stays.py", "--tracks", str(tdir(s))] + GATES + ["--dump-candidates", str(raw)], cwd=ROOT,
                           capture_output=True, text=True, env=ENV)
        if not raw.exists():
            sys.exit(f"seq {s:03d}: no candidate dump\n{p.stdout[-400:]}{p.stderr[-400:]}")
        rows = list(csv.DictReader(open(raw)))
        for r in rows:
            out.append({"cand": f"{s:03d}_{r['end_seg']}_{r['start_seg']}", "seq": s, **{k: r[k] for k in
                        ["end_track", "start_track", "end_frame", "start_frame"] + NAMES}})
        print(f"seq {s:03d}: {len(rows)} candidates")
    with open(POOL, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print(f"Wrote {POOL}: {len(out)} candidates from {len(seqs)} train sequences")

if not a.serve:
    sys.exit(0)

# ---------------------------------------------------------------- serve
import cv2  # noqa: E402

if not POOL.exists():
    sys.exit("Stopped: no candidate pool yet (run --build first)")
pool = {r["cand"]: r for r in csv.DictReader(open(POOL)) if int(r["seq"]) in set(seqs)}
cands = sorted(pool)
X = np.array([[float(pool[c][k]) for k in NAMES] for c in cands])
LABEL = {"S": 1, "D": 0, "H": 0}
lock, tlock = threading.Lock(), threading.Lock()
tracks_mem = {}
rng = np.random.default_rng(a.seed)
state = {"answers": {}, "log": [], "model": None, "fitted_at": -1, "queue": [], "cache": {}}


def load_answers():
    if ANS.exists():
        for line in ANS.read_text().splitlines():
            e = json.loads(line)
            state["log"].append(e)
            if e["answer"] == "Z":
                state["answers"].pop(e["cand"], None)
            else:
                state["answers"][e["cand"]] = e


def write_labels():
    """Current labels in the 36f format (clip = AL_seqNNN), unsure answers left out."""
    with open(LAB, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["clip"] + NAMES + ["label"])
        for c, e in sorted(state["answers"].items()):
            if e["answer"] in LABEL and c in pool:
                w.writerow([f"AL_seq{int(pool[c]['seq']):03d}"] + [pool[c][k] for k in NAMES] + [LABEL[e["answer"]]])


def train_labels():
    """All train labels: clicked train windows (TRnn_candidates.csv from 36f --build) + answers so far."""
    Xs, ys = [], []
    for f in sorted(LINKS.glob("TR*_candidates.csv")):
        for r in csv.DictReader(open(f)):
            Xs.append([float(r[k]) for k in NAMES]); ys.append(int(r["label"]))
    for c, e in state["answers"].items():
        if e["answer"] in LABEL and c in pool:
            Xs.append([float(pool[c][k]) for k in NAMES]); ys.append(LABEL[e["answer"]])
    return np.array(Xs), np.array(ys)


def next_cand():
    """Random at the start and with --random-share, otherwise the open candidate with p(same) closest to 0.5."""
    n = len(state["answers"])
    open_ = [i for i, c in enumerate(cands) if c not in state["answers"] and c not in state["queue"]]
    if not open_:
        return None, None, None
    if n // REFIT != state["fitted_at"] and n >= START_RANDOM:
        Xt, yt = train_labels()
        if len(set(yt.tolist())) == 2:
            state["model"], state["fitted_at"] = LinkModel.fit(Xt, yt), n // REFIT
    if n < START_RANDOM or state["model"] is None or rng.random() < a.random_share:
        return cands[open_[rng.integers(len(open_))]], "random", None
    p = state["model"].prob(X[open_])
    k = int(np.argmin(np.abs(p - 0.5)))
    return cands[open_[k]], "uncertain", float(p[k])


def track_rows(s, tids):
    """Rows (frame, cx, cy) of some tracks of one sequence, cached per sequence."""
    with tlock:
        if s not in tracks_mem:
            T = defaultdict(list)
            with gzip.open(tdir(s) / "tracks.csv.gz", "rt") as fh:
                for r in csv.DictReader(fh):
                    T[int(r["track_id"])].append((int(r["frame"]), float(r["cx"]), float(r["cy"])))
            if len(tracks_mem) >= 3:                                  # a few sequences in memory
                tracks_mem.pop(next(iter(tracks_mem)))
            tracks_mem[s] = T
        return [tracks_mem[s][t] for t in tids]


def render(c):
    """The question clip: frames around the gap, raw and with the two pieces drawn, as JPEG data URLs."""
    r = pool[c]
    s, fe, fs = int(r["seq"]), int(r["end_frame"]), int(r["start_frame"])
    A, B = track_rows(s, [int(r["end_track"]), int(r["start_track"])])
    A = [p for p in A if p[0] <= fe]
    B = [p for p in B if p[0] >= fs]
    f0, f1 = max(0, min(fe, fs) - CTX), min(SEQ_FRAMES - 1, max(fe, fs) + CTX)
    a_end, b_start = A[-1], B[0]
    mx, my = (a_end[1] + b_start[1]) / 2, (a_end[2] + b_start[2]) / 2
    cap = cv2.VideoCapture(str(VIDEOS / f"rec2123_seq{s:03d}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    raw, ovl = [], []
    for f in range(f0, f1 + 1):
        ok, img = cap.read()
        if not ok:
            break
        if (f - f0) % STEP:
            continue
        H, W = img.shape[:2]
        x0 = int(np.clip(mx - HALF, 0, W - 2 * HALF)); y0 = int(np.clip(my - HALF, 0, H - 2 * HALF))
        crop = cv2.resize(img[y0:y0 + 2 * HALF, x0:x0 + 2 * HALF], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        raw.append(crop.copy())
        P = lambda p: (int((p[1] - x0) * ZOOM), int((p[2] - y0) * ZOOM))   # noqa: E731
        for rows, col, lab, live in ((A, (0, 215, 255), "A", f <= fe), (B, (255, 220, 0), "B", f >= fs)):
            seen = [p for p in rows if p[0] <= f]
            if len(seen) > 1:
                cv2.polylines(crop, [np.array([P(p) for p in seen[-60:]], np.int32)], False, col, 1, cv2.LINE_AA)
            if lab == "A":
                pt = P(seen[-1]) if seen else None
            else:
                pt = P(seen[-1]) if seen else P(rows[0])
            if pt is None:
                continue
            if live:
                cv2.circle(crop, pt, 34, col, 2, cv2.LINE_AA)
            else:                                                   # A after its end / B before its start: dashed hint
                for k in range(0, 360, 40):
                    cv2.ellipse(crop, pt, (34, 34), 0, k, k + 20, col, 1, cv2.LINE_AA)
            cv2.putText(crop, lab, (pt[0] + 28, pt[1] - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        ovl.append(crop)
    cap.release()
    enc = lambda im: "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()  # noqa: E731
    gap = (fs - fe) / 59.94
    return {"cand": c, "seq": s, "raw": [enc(i) for i in raw], "ovl": [enc(i) for i in ovl], "f0": f0, "step": STEP, "fe": fe, "fs": fs,
            "info": f"seq {s:03d} · A ends frame {fe}, B starts frame {fs} · gap {gap:+.2f} s · {float(r['dist']):.0f} px"}


def prepare():
    """Keep two questions rendered ahead, so the next one appears at once."""
    while True:
        with lock:
            if len(state["queue"]) >= 2:
                return
            c, mode, p = next_cand()
            if c is None:
                return
            state["queue"].append(c)
        q = render(c)
        q.update(mode=mode, p_model=p)
        with lock:
            state["cache"][("q", c)] = q


def counts():
    v = [e["answer"] for e in state["answers"].values()]
    return {"n": len(v), "S": v.count("S"), "D": v.count("D"), "H": v.count("H"), "F": v.count("F"), "U": v.count("U"), "pool": len(cands)}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Same bee?</title><style>
:root{--bg:#16130d;--fg:#f3ead7;--mut:#a89c84;--a:#ffd700;--b:#00dcff}
body{margin:0;background:var(--bg);color:var(--fg);font:15px system-ui,sans-serif;display:flex;justify-content:center}
main{padding:16px;max-width:900px}h1{font-size:18px;margin:0 0 6px}#info,#cnt{color:var(--mut);font-size:13px}
canvas{display:block;background:#000;margin:10px 0;border-radius:6px;max-width:100%}
.keys span{display:inline-block;margin:4px 8px 0 0;padding:6px 10px;border:1px solid #5a4e36;border-radius:6px;cursor:pointer}
kbd{font-weight:700;color:var(--a)}#bar{height:8px;background:#2a2418;position:relative;border-radius:4px;width:440px;max-width:100%}
#bar div{position:absolute;top:0;height:8px;border-radius:4px}#ph{width:2px;background:#fff}
#prog{height:14px;background:#2a2418;border-radius:7px;overflow:hidden;margin:6px 0 2px;max-width:440px}#pf{height:100%;width:0;background:linear-gradient(90deg,#c98a12,#ffd700);transition:width .3s}
#ptxt{font-size:13px;color:var(--fg)}
#ms{margin:6px 0;font-size:14px;letter-spacing:.5px}#ms span{display:inline-block;margin-right:8px;color:var(--mut)}#ms span.ok{color:#8fd16a;font-weight:700}
#flash{position:fixed;top:24px;left:50%;transform:translateX(-50%);background:#8fd16a;color:#16130d;font-weight:700;padding:10px 18px;border-radius:8px;opacity:0;transition:opacity .4s}</style></head><body><main>
<h1>Is <span style="color:var(--a)">A</span> the same bee as <span style="color:var(--b)">B</span>?</h1>
<div id="info">loading…</div><canvas id="cv" width="440" height="440"></canvas><div id="bar"><div id="ba"></div><div id="bb"></div><div id="ph"></div></div>
<div class="keys"><span data-k="S"><kbd>S</kbd> same bee</span><span data-k="D"><kbd>D</kbd> different bees</span>
<span data-k="H"><kbd>H</kbd> A went into the hive</span><span data-k="F"><kbd>F</kbd> flying bee</span><span data-k="U"><kbd>U</kbd> can't tell</span><span data-k="Z"><kbd>Z</kbd> undo</span></div>
<div id="ms"></div><div id="prog"><div id="pf"></div></div><div id="ptxt"></div><div id="flash"></div><p id="cnt"></p><p style="color:var(--mut);font-size:13px">Space pause · ← → step · O overlay on/off · , . slower/faster (starts at 0.8x).
Judge the bees in the video, the rings only show which pieces are asked about.</p></main><script>
let q=null,imgs={raw:[],ovl:[]},i=0,play=true,ovl=true,speed=0.8,t=null;const cv=document.getElementById('cv'),cx=cv.getContext('2d');
function load(){fetch('/next').then(r=>r.json()).then(d=>{if(!d.q){document.getElementById('info').textContent='No open candidates left.';return}
q=d.q;imgs={raw:q.raw.map(s=>{let m=new Image();m.src=s;return m}),ovl:q.ovl.map(s=>{let m=new Image();m.src=s;return m})};i=0;
document.getElementById('info').textContent=q.info;cnt(d.counts);bar();})}
const STEP_MS=100,times=[];let lastDone=null;
function prog(c){const done=Math.floor(c.n/STEP_MS),goal=(done+1)*STEP_MS,inb=c.n-done*STEP_MS,use=c.S+c.D+c.H;
let h='';for(let k=1;k<=Math.max(5,done+1);k++)h+=k<=done?`<span class="ok">✓ ${k*STEP_MS}</span>`:`<span>○ ${k*STEP_MS}</span>`;
document.getElementById('ms').innerHTML=h;document.getElementById('pf').style.width=`${100*inb/STEP_MS}%`;
if(lastDone!==null&&done>lastDone){const f=document.getElementById('flash');f.textContent=`✓ ${done*STEP_MS} answers done`;f.style.opacity=1;setTimeout(()=>f.style.opacity=0,2500)}lastDone=done;
let pace='';if(times.length>2){const d=(times[times.length-1]-times[0])/1000/(times.length-1);pace=` · ${d.toFixed(1)} s per answer · ~${Math.ceil(d*(goal-c.n)/60)} min to ${goal}`}
document.getElementById('ptxt').textContent=`${c.n} / ${goal} · ${use} usable link labels${pace}`}
function cnt(c){prog(c);document.getElementById('cnt').textContent=`${c.n} answered (same ${c.S} · different ${c.D} · hive ${c.H} · flying ${c.F} · can't tell ${c.U}) of ${c.pool} candidates`}
function bar(){const n=q.ovl.length*q.step,ba=document.getElementById('ba'),bb=document.getElementById('bb');
ba.style.cssText=`left:0;width:${100*(q.fe-q.f0)/n}%;background:var(--a)`;bb.style.cssText=`left:${100*(q.fs-q.f0)/n}%;right:0;background:var(--b);opacity:.8`}
function draw(){if(!q)return;const L=ovl?imgs.ovl:imgs.raw;if(!L.length)return;i=(i+L.length)%L.length;const m=L[i];
if(m.complete)cx.drawImage(m,0,0,440,440);document.getElementById('ph').style.left=`${100*i/L.length}%`}
function tick(){if(play){i++;draw()}t=setTimeout(tick,50/speed)}tick();
function answer(k){if(!q&&k!=='Z')return;if(k!=='Z'){times.push(Date.now());if(times.length>21)times.shift()}fetch('/answer',{method:'POST',body:JSON.stringify({cand:q?q.cand:null,answer:k})}).then(r=>r.json()).then(d=>{cnt(d.counts);load()})}
document.querySelectorAll('[data-k]').forEach(e=>e.onclick=()=>answer(e.dataset.k));
document.onkeydown=e=>{const k=e.key.toUpperCase();if('SDHUFZ'.includes(k)&&k.length==1)answer(k);else if(e.key==' '){play=!play;e.preventDefault()}
else if(e.key=='ArrowRight'){play=false;i++;draw()}else if(e.key=='ArrowLeft'){play=false;i--;draw()}else if(k=='O'){ovl=!ovl;draw()}
else if(e.key==','){speed=Math.max(.25,speed/2)}else if(e.key=='.'){speed=Math.min(2,speed*2)}};load();</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            return self.send(PAGE, "text/html; charset=utf-8")
        if self.path == "/next":
            prepare()
            for _ in range(600):                                      # the first question may still be rendering
                with lock:
                    q = state["cache"].get(("q", state["queue"][0])) if state["queue"] else None
                    c = counts()
                    if q is not None or not state["queue"]:
                        break
                threading.Event().wait(0.05)
            threading.Thread(target=prepare, daemon=True).start()
            return self.send(json.dumps({"q": q, "counts": c}))
        self.send_error(404)

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with lock:
            if d["answer"] == "Z":
                if not state["log"]:
                    return self.send(json.dumps({"counts": counts()}))
                last = next((e for e in reversed(state["log"]) if e["answer"] != "Z" and e["cand"] in state["answers"]), None)
                if last is None:
                    return self.send(json.dumps({"counts": counts()}))
                e = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cand": last["cand"], "answer": "Z"}
                state["answers"].pop(last["cand"], None)
                state["queue"].insert(0, last["cand"])
                q = render(last["cand"]); q.update(mode=last.get("mode"), p_model=last.get("p_model"))
                state["cache"][("q", last["cand"])] = q
            else:
                c = d["cand"]
                q = state["cache"].pop(("q", c), {})
                e = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cand": c, "answer": d["answer"],
                     "mode": q.get("mode"), "p_model": q.get("p_model"), "n_before": len(state["answers"])}
                state["answers"][c] = e
                if c in state["queue"]:
                    state["queue"].remove(c)
            state["log"].append(e)
            with open(ANS, "a") as fh:
                fh.write(json.dumps(e) + "\n")
            write_labels()
            cnt = counts()
        self.send(json.dumps({"counts": cnt}))


load_answers()
print(f"{len(cands)} candidates from train sequences {seqs}; {len(state['answers'])} answered so far")
for port in (a.port, 0):
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        break
    except OSError:
        continue
url = f"http://127.0.0.1:{srv.server_address[1]}/"
print(f"Open {url}  (Ctrl+C to stop; every answer is saved at once)")
if not a.no_browser:
    webbrowser.open(url)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    print("\nStopped.")
