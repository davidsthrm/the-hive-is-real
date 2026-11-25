"""Phase 4 end: freeze every setting, then run the one-time test (Level 1 frames + Level 3 stays) exactly once.

Run:  .venv/bin/python scripts/36g_final_test.py --dry-run --scratch <dir>                    the whole chain on val, outputs in <dir>
      .venv/bin/python scripts/36g_final_test.py --freeze --tau 12.5 --t1-scored-s 60 --min-stay-s 0.25   (after the commit)
      .venv/bin/python scripts/36g_final_test.py --run                         the one-time test (after committing the manifest)
      .venv/bin/python scripts/36g_final_test.py --run --resume                continue a run that stopped (finished steps kept)
Input:  the frozen pipeline (decisions 82-84): detector v1 data/models/session2/y26s_l12_n40_s0 (weights sha256 checked against
        every cached sequence), the val operating points in reports/models/{yolo26,baseline}/eval/.../*_val.json, the tracker
        config of the V1 P1 run, the stay settings below, tau from reports/phase5/survival/<pipeline>__<tag>/summary.json
        (scripts/40_survival.py), config/gt_clips_v2.json; at --run the test stay answers data/ground_truth/test/ (T1, T3)
Output: reports/phase4/freeze/freeze_manifest.json   every frozen value + sha256 of every frozen file (numbers only)
        reports/phase4/test_access.log               FREEZE / RUN START / RUN END lines; every script run with --final-test
                                                     adds an ACCESS line (src/tuersteher/testgate.py) and refuses without a FREEZE
        --run: Level 1 reports/models/yolo26/eval/final_test/, reports/models/baseline/eval/final_test/ (baseline on 2125
               with its pixel sizes converted by the bee length, nothing tuned there; decided 24.11.); Level 3 reports/phase4/test/<clip>__<variant>.json/.md + summary.md;
               tracks/stays in data/ (git-ignored)
        --dry-run: Level 1 + Level 3 on val into --scratch (new val prediction files data/predictions/dryrun2_*_val.json),
               plus a check of the 2125 stays file name; nothing is logged, no test data is read

Rules (AGENTS.md "Evaluation protocol", decisions 48, 69, 81, 83, lecture S.44; review 23.11.):
- --freeze refuses a dirty git tree (the commit must hold the code that runs), any earlier line in the access log (the
  test must be untouched), and a second freeze once a run started. T1's scored window is fixed here by clicking effort
  (decision 81: 60 s, or 30 s if it could not be searched fully; David reads it off the clicker's start page). The
  shortest predicted stay that counts (--min-stay-s: 0 = all, 0.25 = longer than the flicker window, as the tau fit) is
  frozen too. Nothing in data/ground_truth/test/ is opened by --freeze.
- --run checks the manifest against the log, every frozen file against its sha256, that the manifest and the log are
  committed and HEAD descends from the frozen commit; then (allowed after the freeze) that T1 and T3 are clicked far
  enough (done flag / furthest frame only), and pins their sha256 in the RUN START line before the first test frame or
  label is read. It runs once: a second --run is refused, --resume only continues a started, unfinished run with the
  same test answers.
- Level 1: 24_predict.py / 23_baseline.py on the test frames (baseline per recording, 2125 with --bee-scale; a failing
  2125 baseline is logged, not fatal), 22_eval_masks.py with the val operating point (--conf).
  Level 3: 31 -> 32 -> 33 on T1 (2123 seq 070-071) and T3 (2125 seq 007-008) with the frozen settings, scored by
  36_eval_stays.py with tau; primary = click lag 15 + bee scale + lost censored (decision 83); variants without click lag,
  lost = ended, and for T3 without bee scale (stays and scorer in raw pixels; in 2123 bee scale changes nothing). V1 is
  scored with the same frozen settings for the side-by-side val number.
- The dry run builds every command with the same functions as --run.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tuersteher import testgate  # noqa: E402

PY = str(ROOT / ".venv/bin/python")
LOG, MANIFEST = testgate.LOG, testgate.MANIFEST
FPS = 59.94
DET_RUN = "data/models/session2/y26s_l12_n40_s0"
DET_NAME = "y26s_l12_n40_s0"
DET_VAL = "reports/models/yolo26/eval/learning_curve/y26s_l12_n40_s0_val.json"
BASE_VAL = "reports/models/baseline/eval/baseline_l12_val.json"
P1_RUN = "data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s__P1"
P1_TRACKER = dict(tracker_type="bytetrack", track_high_thresh=0.6, new_track_thresh=0.7, match_thresh=0.7)
TRACK_ARGS = ["--tracker", "bytetrack", "--buffer-s", "1", "--set", "track_high_thresh=0.6", "new_track_thresh=0.7",
              "match_thresh=0.7", "--tag", "P1"]
STAY_ARGS = ["--relink-mode", "global", "--relink-gap-s", "1", "--relink-dist", "20", "--relink-overlap-s", "0", "--relink-hive", "0"]
P1_TAG_2123 = "f0.25_g1_d20_k2_cd40_nc0.25_h25_b15_G_o0_v0_hv0_bs"
SURVIVAL = f"reports/phase5/survival/{DET_NAME}__bytetrack_b1s__P1__{P1_TAG_2123}/summary.json"
SCORER = dict(gate=40, min_tiou=0.1, click_lag=15, d5="censored", boot=2000, seed=0, taus=[2, 5, 10, 12.5, 15, 20, 30])
CLIPS = {"T1": dict(rec=2123, seqs=[70, 71]), "T3": dict(rec=2125, seqs=[7, 8]), "V1": dict(rec=2123, seqs=[63, 64, 65])}
GT_TEST = {c: ROOT / "data/ground_truth/test" / f"stays_{c}_rec{CLIPS[c]['rec']}_seq{CLIPS[c]['seqs'][0]:03d}-{CLIPS[c]['seqs'][-1]:03d}"
           for c in ("T1", "T3")}
OUT_WHITELIST = ("reports/phase4/test/", "reports/models/yolo26/eval/final_test/", "reports/models/baseline/eval/final_test/",
                 "reports/phase4/test_access.log")
FROZEN_FILES = ["scripts/22_eval_masks.py", "scripts/23_baseline.py", "scripts/24_predict.py", "scripts/31_detect_video.py",
                "scripts/32_track.py", "scripts/33_stays.py", "scripts/36_eval_stays.py", "scripts/36g_final_test.py",
                "src/tuersteher/scoring.py", "src/tuersteher/labels.py", "src/tuersteher/data.py", "src/tuersteher/tracking.py",
                "src/tuersteher/linking.py", "src/tuersteher/testgate.py", "config/roi.json", "config/gt_clips_v2.json",
                "splits/split_v1.json", "docs/method/stay_protocol_v1.md", "docs/method/annotation_policy_v1.2.md",
                "requirements.txt", f"{DET_RUN}/weights/best.pt", DET_VAL, BASE_VAL, f"{P1_RUN}/meta.json", SURVIVAL]

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
mode = ap.add_mutually_exclusive_group(required=True)
mode.add_argument("--freeze", action="store_true", help="write the freeze manifest and the FREEZE log line")
mode.add_argument("--run", action="store_true", help="the one-time test (needs the committed freeze manifest)")
mode.add_argument("--dry-run", action="store_true", help="the same chain on val into --scratch; nothing is logged")
ap.add_argument("--tau", type=float, help="--freeze: the frozen lingering threshold in s (David's choice from the tau fit)")
ap.add_argument("--t1-scored-s", type=int, choices=[30, 60], help="--freeze: scored seconds of T1 (decision 81: 60, or 30 by effort)")
ap.add_argument("--min-stay-s", type=float, choices=[0.0, 0.25], help="--freeze/--dry-run: predicted stays no longer than this "
                "are not scored (0 = all; 0.25 = longer than the flicker window, the population of the tau fit)")
ap.add_argument("--refreeze", action="store_true", help="--freeze: replace an earlier freeze (only while the log holds FREEZE lines only)")
ap.add_argument("--resume", action="store_true", help="--run: continue a started, unfinished run; finished steps are kept")
ap.add_argument("--scratch", type=Path, help="--dry-run: output folder outside the repo (required for the dry run)")
ap.add_argument("--tau-dry", type=float, default=12.5, help="--dry-run: tau to use (default 12.5)")
a = ap.parse_args()
if not a.freeze and (a.tau is not None or a.t1_scored_s is not None or a.refreeze):
    ap.error("--tau, --t1-scored-s and --refreeze belong to --freeze")
if not a.run and a.resume:
    ap.error("--resume belongs to --run")
if not a.dry_run and (a.scratch or a.tau_dry != 12.5):
    ap.error("--scratch and --tau-dry belong to --dry-run")
rel = lambda p: str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else str(p)
now = lambda: datetime.now().isoformat(timespec="seconds")
sha = lambda path: testgate.sha256(ROOT / path)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def git_ok(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).returncode == 0


def git_dirty():
    """Paths with changes (tracked or untracked, not ignored), from `git status --porcelain=v1 -z`."""
    out, paths = git("status", "--porcelain=v1", "-z"), []
    parts = out.split("\0")
    i = 0
    while i < len(parts):
        e = parts[i]
        if len(e) > 3:
            paths.append(e[3:])
            if e[0] in "RC":                            # rename/copy: the next field is the old path
                i += 1
        i += 1
    return paths


def log_lines():
    return LOG.read_text().splitlines() if LOG.exists() else []


def sh(cmd, final):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    if r.returncode:
        sys.exit(f"Stopped: step failed (exit {r.returncode}); fix it and continue with "
                 f"{'--run --resume (only if nothing frozen has to change)' if final else '--dry-run'}")


def stays_name(tdir, bee_scale):
    """The exact stays file name 33_stays.py writes for these settings and this recording (pixel settings scaled)."""
    r = subprocess.run([PY, "scripts/33_stays.py", "--tracks", str(tdir), *STAY_ARGS] + (["--bee-scale"] if bee_scale else [])
                       + ["--print-tag"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"Stopped: 33_stays.py --print-tag failed: {r.stderr.strip()}")
    return r.stdout.strip()


# ---------------------------------------------------------------- the chain (shared by --run and --dry-run)
def level1(split, final, out_det, out_base, conf, conf_base, prefix=""):
    """Detector and baseline on the labelled frames of `split`, scored at the val operating points. The baseline runs per
    recording: 2123 with its own values (the proven path; a failure stops the run), 2125 with --bee-scale (pixel sizes
    converted by the bee length of config/roi.json, decided 24.11.; a failure there is logged and the run goes on with
    the 2123 baseline only, scored on 2123 frames). The parts are merged, so 22_eval_masks.py reports the 2123 - 2125 gap."""
    tf = ["--final-test"] if final else []
    det_pred = ROOT / f"data/predictions/{prefix}{DET_NAME}_{split}.json"
    if not det_pred.exists():
        sh([PY, "scripts/24_predict.py", "--run", DET_RUN, "--split", split, "--name", f"{prefix}{DET_NAME}", *tf], final)
    recs = sorted({im["rec"] for im in json.loads((ROOT / f"data/converted/v1.2_round12_img2/coco/{split}.json").read_text())["images"]})
    parts, failed = [], []
    for rec in recs:
        part = ROOT / f"data/predictions/{prefix}baseline_rec{rec}_{split}.json"
        if not part.exists():
            cmd = [PY, "scripts/23_baseline.py", "--split", split, "--rec", rec, "--name", f"{prefix}baseline_rec{rec}", *tf] \
                + (["--bee-scale"] if rec != 2123 else [])
            if rec == 2123:
                sh(cmd, final)
            else:
                print("$", " ".join(str(c) for c in cmd), flush=True)
                if subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode:
                    failed.append(rec)
                    if final:
                        with LOG.open("a") as fh:
                            fh.write(f"NOTE\t{now()}\tbaseline rec {rec} failed; Level 1 baseline scored on 2123 only\n")
        if part.exists():
            parts.append(part)
    base_pred = ROOT / f"data/predictions/{prefix}baseline_{split}.json"
    if not base_pred.exists():
        P_ = [json.loads(p_.read_text()) for p_ in parts]
        base_pred.write_text(json.dumps({"info": dict(P_[0]["info"], parts=[rel(p_) for p_ in parts]),
                                         "predictions": [x for q in P_ for x in q["predictions"]]}))
    base_recs = json.loads(base_pred.read_text())["info"]["parts"]
    rec_filter = [] if len(base_recs) == len(recs) else ["--rec", "2123"]          # a failed part: score 2123 frames only
    outs = []
    for pred, conf_, out, nm, rec in ((det_pred, conf, out_det, DET_NAME, []), (base_pred, conf_base, out_base, "baseline_l12", rec_filter)):
        if not (Path(out) / f"{nm}_{split}.json").exists():         # 22_eval_masks.py writes <name>_<split>.json
            sh([PY, "scripts/22_eval_masks.py", "--pred", rel(pred), "--split", split, "--conf", conf_, "--out", out,
                "--name", nm, *rec, *tf], final)
        outs.append(Path(out) / f"{nm}_{split}.json")
    return outs


def level3(clip, tau, final, out_dir, min_stay_s, track_root=None, t_scored=None):
    """Detection (if not cached) -> tracking -> stays -> scoring with the primary setting and the variants."""
    c = CLIPS[clip]
    seqs = [str(s) for s in c["seqs"]]
    span = f"rec{c['rec']}_seq{c['seqs'][0]:03d}-{c['seqs'][-1]:03d}"
    tf = ["--final-test"] if final else []
    cache = ROOT / "data/detections" / DET_NAME
    w_sha = sha(f"{DET_RUN}/weights/best.pt")
    todo = [s for s in c["seqs"] if not (cache / f"rec{c['rec']}_seq{s:03d}.jsonl.gz").exists()]
    if todo:
        sh([PY, "scripts/31_detect_video.py", "--rec", c["rec"], "--seqs", *todo, *tf], final)
    for s in c["seqs"]:                                   # every cached sequence must come from the frozen weights
        m = cache / f"rec{c['rec']}_seq{s:03d}.meta.json"
        if json.loads(m.read_text())["weights_sha256"] != w_sha:
            sys.exit(f"Stopped: {rel(m)} was made with other weights")
    troot = Path(track_root) if track_root else ROOT / "data/tracks"
    tdir = troot / span / f"{DET_NAME}__bytetrack_b1s__P1"
    if not (tdir / "meta.json").exists():
        sh([PY, "scripts/32_track.py", "--rec", c["rec"], "--seqs", *seqs, *TRACK_ARGS, *tf]
           + (["--out-root", troot] if track_root else []), final)
    tm = json.loads((tdir / "meta.json").read_text())
    if any(tm["tracker_config"][k] != v for k, v in P1_TRACKER.items()) or tm["buffer_s"] != 1.0 or tm["seqs"] != c["seqs"]:
        sys.exit(f"Stopped: {rel(tdir)} is not the frozen P1 tracking of {span}")
    stays = {}
    for bs in ([True, False] if c["rec"] != 2123 else [True]):
        nm = stays_name(tdir, bs)
        if not (tdir / nm).exists():
            sh([PY, "scripts/33_stays.py", "--tracks", tdir, *STAY_ARGS] + (["--bee-scale"] if bs else []), final)
        if not (tdir / nm).exists():
            sys.exit(f"Stopped: {rel(tdir / nm)} was not written")
        stays[bs] = tdir / nm
    variants = {"primary": (True, []), "no_click_lag": (True, ["--click-lag", "0"]), "lost_ended": (True, ["--d5", "ended"])}
    if c["rec"] != 2123:                                  # bee scale converts pixel settings only outside 2123
        variants["no_bee_scale"] = (False, [])
    outs = []
    for v, (bs, extra) in variants.items():
        name = f"{clip}__{v}"
        if (Path(out_dir) / f"{name}.json").exists():
            outs.append(Path(out_dir) / f"{name}.json"); continue
        args = ["--clip", clip, "--pred", rel(stays[bs]), "--tau", tau, "--gate", SCORER["gate"], "--min-tiou", SCORER["min_tiou"],
                "--d5", SCORER["d5"], "--click-lag", SCORER["click_lag"], "--boot", SCORER["boot"], "--seed", SCORER["seed"],
                "--taus", *SCORER["taus"], "--pred-min-s", min_stay_s, "--out", out_dir, "--name", name] \
            + (["--eval-until-s", t_scored] if t_scored else []) + (["--bee-scale"] if bs else []) + extra   # later flags win
        sh([PY, "scripts/36_eval_stays.py", *args, *tf], final)
        outs.append(Path(out_dir) / f"{name}.json")
    return outs


def summary_md(results, out_dir, tau, min_stay_s, title):
    rows = ["| clip | variant | arrivals share true | arrivals share pred | **arrivals share diff** [95 %] (n true / pred) | "
            "lingering F1 [95 %] | P | R | mostly tracked | all-stays KM diff (comparison) | dwell abs err median (s) | GT stays | "
            "pred stays |", "|" + "---|" * 13]
    for p in results:
        r = json.loads(Path(p).read_text())
        ci = lambda k: f"[{r['ci95'][k][0]:.2f}, {r['ci95'][k][1]:.2f}]"
        clip, v = Path(p).stem.split("__")
        rows.append(f"| {clip} | {v} | {r['km_known_true']:.2f} | {r['km_known_pred']:.2f} | **{r['km_known_diff']:+.2f}** "
                    f"{ci('km_known_diff')} ({r['km_known_n_true']} / {r['km_known_n_pred']}) | {r['F1']:.2f} {ci('F1')} | "
                    f"{r['P']:.2f} | {r['R']:.2f} | {r['mostly_tracked_tiou50']:.2f} | {r['km_share_diff']:+.2f} | "
                    f"{r['dwell_abs_err_median']:.2f} | {r['n_gt']} | {r['n_pred']} |")
    text = (f"# {title}\n\nGenerated by `scripts/36g_final_test.py` on {now()[:10]}; tau {tau:g} s (frozen), predicted stays "
            f"longer than {min_stay_s:g} s, detector v1, P1, positive class = lingering. Arrivals share = Kaplan-Meier S(tau) on "
            "stays with an observed start (D4, the headline); the all-stays number is a comparison value only (biased upward). "
            "Intervals: cluster bootstrap over stays (one clip each: optimistic).\n\n" + "\n".join(rows) + "\n")
    (Path(out_dir) / "summary.md").write_text(text)
    print(text)


# ---------------------------------------------------------------- dry run (val only)
if a.dry_run:
    if not a.scratch or a.scratch.resolve().is_relative_to(ROOT):
        sys.exit("Stopped: --dry-run needs --scratch <folder outside the repo>")
    mss = 0.25 if a.min_stay_s is None else a.min_stay_s
    out = a.scratch / "level3"; out.mkdir(parents=True, exist_ok=True)
    fake = a.scratch / "fake2125" / "P1"; fake.mkdir(parents=True, exist_ok=True)    # 2125 stays name (no 2125 data read)
    m = json.loads((ROOT / P1_RUN / "meta.json").read_text()); m.update(rec=2125, seqs=CLIPS["T3"]["seqs"], span="rec2125_seq007-008")
    (fake / "meta.json").write_text(json.dumps(m))
    n_bs, n_raw = stays_name(fake, True), stays_name(fake, False)
    if not ("_d30_" in n_bs and "_cd60_" in n_bs and n_bs.endswith("_bs.csv") and "_d20_" in n_raw):
        sys.exit(f"Stopped: unexpected 2125 stays names {n_bs} / {n_raw}")
    print(f"2125 stays names: bee scale {n_bs}, raw {n_raw}")
    l1 = level1("val", False, a.scratch / "level1_det", a.scratch / "level1_base", json.loads((ROOT / DET_VAL).read_text())["conf"],
                json.loads((ROOT / BASE_VAL).read_text())["conf"], prefix="dryrun2_")
    res = level3("V1", a.tau_dry, False, out, mss, track_root=a.scratch / "tracks")
    res += [Path(p) for p in level3("V1", a.tau_dry, False, a.scratch / "level3_10s", mss, track_root=a.scratch / "tracks",
                                     t_scored=10)[:1]]
    summary_md(res, out, a.tau_dry, mss, "Dry run on V1 (val) - plumbing check, not a result (last row: --eval-until-s 10)")
    for p in l1:
        r = json.loads(p.read_text())
        print(f"Level 1 dry run {rel(p)}: groups {list(r['groups'])}")
    sys.exit(0)

# ---------------------------------------------------------------- freeze
if a.freeze:
    if a.tau is None or a.t1_scored_s is None or a.min_stay_s is None:
        sys.exit("Stopped: --freeze needs --tau (s), --t1-scored-s (30 or 60) and --min-stay-s (0 or 0.25)")
    lines = log_lines()
    if any(not l.startswith("FREEZE\t") for l in lines):
        sys.exit(f"Stopped: {rel(LOG)} holds more than FREEZE lines (the test was touched or a run started); no (re)freeze")
    if lines and not a.refreeze:
        sys.exit("Stopped: already frozen (see the log); --refreeze replaces it while nothing else is in the log")
    dirty = git_dirty()
    if dirty:
        sys.exit("Stopped: commit everything first; the freeze records the commit that runs. Changed: " + ", ".join(dirty[:20]))
    missing = [f for f in FROZEN_FILES if not (ROOT / f).exists()]
    if missing:
        sys.exit(f"Stopped: frozen inputs missing: {missing}")
    surv = json.loads((ROOT / SURVIVAL).read_text())
    w_sha = sha(f"{DET_RUN}/weights/best.pt")
    cache_meta = json.loads((ROOT / f"data/detections/{DET_NAME}/rec2123_seq063.meta.json").read_text())
    if cache_meta["weights_sha256"] != w_sha:
        sys.exit("Stopped: the detection cache was not made with the frozen weights")
    p1 = json.loads((ROOT / P1_RUN / "meta.json").read_text())
    if any(p1["tracker_config"][k] != v for k, v in P1_TRACKER.items()) or p1["buffer_s"] != 1.0:
        sys.exit(f"Stopped: {P1_RUN} is not the P1 tracker of TRACK_ARGS: {p1['tracker_config']}")
    import platform
    import ultralytics
    man = dict(
        frozen_at=now(), git_commit=git("rev-parse", "HEAD").strip(), git_branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
        detector=dict(run=DET_RUN, weights_sha256=w_sha, predict_args=cache_meta["predict_args"],
                      operating_conf=json.loads((ROOT / DET_VAL).read_text())["conf"], operating_conf_from=DET_VAL),
        baseline=dict(variant="tuned", recordings={"2123": "own values", "2125": "--bee-scale (pixel sizes x bee length)"},
                      operating_conf=json.loads((ROOT / BASE_VAL).read_text())["conf"],
                      operating_conf_from=BASE_VAL),
        tracker=dict(args=TRACK_ARGS, tracker_config=p1["tracker_config"], buffer_s=p1["buffer_s"], fps=p1["fps"]),
        stays=dict(args=STAY_ARGS, bee_scale=True, tag_2123=P1_TAG_2123, min_stay_s=a.min_stay_s),
        tau=dict(value=a.tau, fitted_tc=surv["tau"]["tc"], fitted_ci95=surv["tau"]["ci95"], from_=SURVIVAL),
        scorer=SCORER, clips={"T1": dict(CLIPS["T1"], scored_s=a.t1_scored_s), "T3": dict(CLIPS["T3"], scored_s=60),
                              "V1": dict(CLIPS["V1"], scored_s=30, role="val, side by side")},
        level1=dict(gt="v1.2_round12_img2", split="test"),
        files_sha256={f: sha(f) for f in FROZEN_FILES},
        versions=dict(python=platform.python_version(), ultralytics=ultralytics.__version__))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(man, indent=1))
    with LOG.open("a") as fh:
        fh.write(f"FREEZE\t{now()}\tcommit {man['git_commit']}\tmanifest sha256 {testgate.sha256(MANIFEST)}\ttau {a.tau:g}\t"
                 f"T1 scored {a.t1_scored_s} s\tmin stay {a.min_stay_s:g} s\n")
    print(f"Wrote {rel(MANIFEST)} and the FREEZE line in {rel(LOG)}. Now commit both:\n"
          f"  git add {rel(MANIFEST)} {rel(LOG)} && git commit -m 'Freeze before the one-time test'\n"
          f"then run: .venv/bin/python scripts/36g_final_test.py --run")
    sys.exit(0)

# ---------------------------------------------------------------- the one-time test
if testgate.frozen_manifest_sha() is None:
    sys.exit("Stopped: no valid freeze (--freeze first; the manifest must match the last FREEZE line)")
lines = log_lines()
started = any(l.startswith("RUN START") for l in lines)
if any(l.startswith("RUN END") for l in lines):
    sys.exit("Stopped: the one-time test is finished (RUN END in the log); nothing can be rerun")
if started and not a.resume:
    sys.exit("Stopped: the one-time test has already started (see the log); only --resume continues it")
if a.resume and not started:
    sys.exit("Stopped: nothing to resume (no RUN START)")
man = json.loads(MANIFEST.read_text())
changed = [f for f, h in man["files_sha256"].items() if sha(f) != h]
if changed:
    sys.exit(f"Stopped: frozen files changed since the freeze: {changed}")
if not (git_ok("ls-files", "--error-unmatch", rel(MANIFEST)) and git_ok("ls-files", "--error-unmatch", rel(LOG))
        and git_ok("diff", "--quiet", "HEAD", "--", rel(MANIFEST))):
    sys.exit("Stopped: commit the freeze manifest and the log first (git add + commit), then --run")
if not git_ok("merge-base", "--is-ancestor", man["git_commit"], "HEAD"):
    sys.exit(f"Stopped: HEAD does not descend from the frozen commit {man['git_commit'][:10]}")
dirty = [p for p in git_dirty() if not p.startswith(OUT_WHITELIST)]
if dirty:
    sys.exit("Stopped: uncommitted changes outside the test outputs: " + ", ".join(dirty[:20]))
# test stay answers: allowed now (after the freeze); only presence, the done flag / furthest frame and the sha256 are read
gt_hash = {}
for clip, base in GT_TEST.items():
    csv_p, meta_p = base.with_suffix(".csv"), base.with_suffix(".meta.json")
    if not (csv_p.exists() and meta_p.exists()):
        sys.exit(f"Stopped: {rel(csv_p)} or its meta.json is missing (click {clip} first)")
    gm = json.loads(meta_p.read_text())
    need = gm["window_frames"][0] + int(round(man["clips"][clip]["scored_s"] * FPS)) - 1
    if not gm.get("done") and gm.get("furthest_frame", -1) < need:
        sys.exit(f"Stopped: {clip} is not clicked through the scored {man['clips'][clip]['scored_s']} s "
                 f"(furthest frame {gm.get('furthest_frame')}, needed {need}); finish clicking (no scoring happened)")
    gt_hash[clip] = testgate.sha256(csv_p)[:16] + "/" + testgate.sha256(meta_p)[:16]
gt_txt = " ".join(f"{k} {v}" for k, v in gt_hash.items())
if started:                                               # resume: the test answers must be the ones pinned at RUN START
    first = next(l for l in lines if l.startswith("RUN START"))
    if f"gt {gt_txt}" not in first:
        sys.exit("Stopped: the test stay answers changed since RUN START; the run cannot be resumed")
with LOG.open("a") as fh:
    fh.write(f"RUN {'RESUME' if started else 'START'}\t{now()}\tcommit {git('rev-parse', 'HEAD').strip()}\t"
             f"manifest sha256 {testgate.sha256(MANIFEST)}\tgt {gt_txt}\n")
tau, mss = man["tau"]["value"], man["stays"]["min_stay_s"]
out = ROOT / "reports/phase4/test"; out.mkdir(parents=True, exist_ok=True)
l1 = level1("test", True, "reports/models/yolo26/eval/final_test", "reports/models/baseline/eval/final_test",
            man["detector"]["operating_conf"], man["baseline"]["operating_conf"])
results = []
for clip in ("T1", "T3", "V1"):
    t_scored = 30 if clip == "T1" and man["clips"]["T1"]["scored_s"] == 30 else None
    results += level3(clip, tau, clip != "V1", out, mss, t_scored=t_scored)
summary_md(results, out, tau, mss, "One-time test: Level 3 (stays) on T1 (2123) and T3 (2125), V1 (val) side by side")
with LOG.open("a") as fh:
    fh.write(f"RUN END\t{now()}\t" + "\t".join(f"{rel(p)} {testgate.sha256(p)[:16]}" for p in l1 + results) + "\n")
print(f"Done. Level 1: {', '.join(rel(p) for p in l1)}; Level 3: {rel(out)}/summary.md; log: {rel(LOG)}")
