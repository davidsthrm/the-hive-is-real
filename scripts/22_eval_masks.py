"""Phase 3 step 3: Level-1 scorer - how good are predicted bee masks on the hand-labelled frames?

Run:  python scripts/22_eval_masks.py --self-test                                check the scorer itself (val labels)
      python scripts/22_eval_masks.py --pred data/predictions/baseline_val.json  score a prediction file on val
      python scripts/22_eval_masks.py --pred data/labelling/selfcheck            second hand labelling = human ceiling
      python scripts/22_eval_masks.py --pred A.json --compare B.json             plus the paired difference A - B
      python scripts/22_eval_masks.py --pred X_test.json --split test --conf 0.4 --final-test    once, end of Phase 4
Input:  data/converted/<gt>/coco/<split>.json   hand labels; bee_crowd and unsure bees are ignore regions
        config/roi.json                         landing board, for the count of bees on the board
        --pred: a prediction file (format in src/tuersteher/scoring.py) or a folder of X-AnyLabeling JSONs
Output: <out>/<name>_<split>.md       tables (numbers only, safe for Git)
        <out>/<name>_<split>.json     the same numbers, per-frame counts, settings
        <out>/<name>_<split>_pr.csv   precision-recall curve at IoU 0.5 per subgroup
        <out> = --out, one folder per model: reports/detector/<model>/eval/<run group>/ (default: the current YOLO26
        training run, reports/detector/yolo26/eval/learning_curve; baseline: --out reports/detector/baseline/eval;
        human ceiling: --out reports/detector/human_ceiling/eval). --log appends to reports/detector/runs.csv.

What is measured (docs/method/evaluation_plan.md Level 1, decision 46; the positive class is "bee", lecture S.263):
- Mask AP50: area under the precision-recall curve when a detection counts as right if its mask overlaps a
  labelled bee with IoU >= 0.5. Headline, because the pipeline only needs the mask centroid. AP50:95 as the
  stricter, COCO-comparable number.
- Precision, recall and F1 at one confidence threshold (the operating point), and the IoU of the matched masks.
- Count error per frame: predicted minus labelled bees whose mask centroid lies on the board.
- Per subgroup (recording x light phase) with 95 % bootstrap intervals (S.40-42, S.255).

Why this way:
- Matching is left to pycocotools (the reference implementation); the AP is recomputed here from its matches,
  because the bootstrap needs it for thousands of resampled frame sets. Both must agree on every run.
- Ignore regions: a detection in a crowd region or on an `unsure` bee counts neither as right nor as wrong
  (policy rules 10, 11, 13); such detections and labels are also left out of the board count.
- Bootstrap: whole frames are drawn with replacement inside each light phase and the pooled score is
  recomputed (not an average of per-frame scores). Frames of one sequence are not independent, so a second
  interval resamples whole sequences as a sensitivity check.
- Operating point: without --conf the threshold with the best F1 on the scored frames is taken. That is a
  choice made on these frames, so it is only allowed on train/val; for test the threshold must be given.
- Test split: refused unless --final-test is set; every test scoring is written to reports/test/test_access.log.
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
from pycocotools import mask as M
from tuersteher.labels import rle
from tuersteher.scoring import (REC, best_f1_conf, bootstrap_weights, ci95, lies_in_region, load_predictions, match,
                                on_board, pool, predictions_from_labels, roi_in_strip, scores)

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("AP50", "AP50:95", "P", "R", "F1", "count_err", "count_abs_err")

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pred", type=Path, help="prediction file (.json) or folder with X-AnyLabeling label files")
ap.add_argument("--split", choices=["train", "val", "test"], default="val", help="which hand labels to score against (default val)")
ap.add_argument("--gt", default="v1.2_round12_img2", help="folder under data/converted/ (default v1.2_round12_img2, the current labels)")
ap.add_argument("--conf", type=float, help="confidence threshold of the operating point (default: best F1 on these frames; required for test)")
ap.add_argument("--compare", type=Path, help="second prediction file B: report the paired difference --pred minus B")
ap.add_argument("--name", help="name of the report files (default: name of --pred)")
ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap (default 0)")
ap.add_argument("--out", type=Path, default=ROOT / "reports/detector/yolo26/eval/learning_curve",
                help="output folder (default reports/detector/yolo26/eval/learning_curve; one folder per model, see docstring)")
ap.add_argument("--rec", type=int, choices=[2123, 2125], help="score only the frames of this recording (e.g. the baseline, "
                "defined for 2123 only)")
ap.add_argument("--final-test", action="store_true", help="confirm the one-time test scoring at the end of Phase 4")
ap.add_argument("--log", action="store_true", help="append one row per scored training run to reports/detector/runs.csv")
ap.add_argument("--self-test", action="store_true", help="run the scorer on synthetic predictions with known answers and stop")
a = ap.parse_args()

if a.split == "test" and (a.self_test or not a.final_test or a.conf is None):
    sys.exit("Stopped: the test set is scored once, at the end of Phase 4 (decisions 27, 34). "
             "That run needs --final-test and --conf (the threshold chosen on val).")
if not a.self_test and a.pred is None:
    ap.error("--pred is required (or use --self-test)")
name = a.name or (a.pred.stem if a.pred else "self-test")
stem = name if name.endswith(f"_{a.split}") else f"{name}_{a.split}"
if a.pred and any((a.out / f"{stem}{end}").resolve() == p.resolve() for end in (".md", ".json", "_pr.csv") for p in (a.pred, a.compare) if p):
    sys.exit(f"Stopped: the report {a.out / stem}.json would overwrite a prediction file. Use another --out or --name.")
GT_FILE = ROOT / "data/converted" / a.gt / "coco" / f"{a.split}.json"
rel = lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def sha(p: Path) -> str:
    """sha256 of a file, or of the sorted (name, sha256) list of the label files in a folder."""
    if p.is_dir():
        return hashlib.sha256("".join(q.name + sha(q) for q in sorted(p.glob("*.json"))).encode()).hexdigest()
    return hashlib.sha256(p.read_bytes()).hexdigest()


if a.split == "test":      # recorded before a single test label is read, so no test scoring can go unlogged
    from tuersteher import testgate                       # and only after the freeze (testgate)
    testgate.require("22_eval_masks.py", f"{name} rec {a.rec or 'all'}")
    log = ROOT / "reports/test/test_access.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    entry = (f"{datetime.now().isoformat(timespec='seconds')}\t{name}\tconf {a.conf!r}\tpred sha256 {sha(a.pred)}"
             + (f"\tcompare sha256 {sha(a.compare)}" if a.compare else "") + f"\tlabels sha256 {sha(GT_FILE)}\n")
    with log.open("a") as fh:
        fh.write(entry)
    print(f"Test access recorded in {rel(log)}")
gt = json.loads(GT_FILE.read_text())
images, anns = gt["images"], gt["annotations"]
if a.rec:                                                 # only the frames of one recording (e.g. the 2123-only baseline)
    images = [im for im in images if im["rec"] == a.rec]
    keep_ids = {im["id"] for im in images}
    anns = [an for an in anns if an["image_id"] in keep_ids]


def self_test() -> None:
    """Synthetic predictions built from the labels, so every expected score is known in advance."""
    rng = np.random.default_rng(0)
    polys = {im["id"]: roi_in_strip(im["rec"]) for im in images}
    bees = [x for x in anns if not x["iscrowd"]]
    vague = [x for x in anns if x["iscrowd"]]
    det = lambda x, s: {"image_id": x["image_id"], "score": float(s), "segmentation": x["segmentation"]}
    perfect = [det(x, rng.uniform(0.5, 1)) for x in bees]
    ok_all = []

    def check(name, ok, detail):
        ok_all.append(bool(ok)); print(f"  {'ok  ' if ok else 'FAIL'}  {name}: {detail}")

    def run(preds, conf):
        fr = match(images, anns, preds); P = pool(fr, conf)
        return fr, P, scores(P)

    one = lambda v: bool(np.isclose(v, 1.0))
    print(f"Self-test on {a.split}: {len(images)} frames, {len(bees)} scored bees, {len(vague)} ignore regions")
    fr, P, s = run(perfect, 0.0)
    check("labels against themselves", one(s["AP50"]) and one(s["AP50:95"]) and one(s["F1"]) and not P["count_err"].any(),
          f"AP50 {s['AP50']:.3f}, AP50:95 {s['AP50:95']:.3f}, F1 {s['F1']:.3f}, count errors {P['count_err'].tolist()}")

    kept = [p for k, p in enumerate(perfect) if k % 4]
    lost_on_board = sum(on_board(x["segmentation"], polys[x["image_id"]]) for k, x in enumerate(bees) if k % 4 == 0)
    fr, P, s = run(kept, 0.0)
    r = len(kept) / len(bees)
    check("every 4th bee missing", one(s["P"]) and np.isclose(s["R"], r) and abs(s["AP50"] - np.mean(REC <= r)) <= 1 / 101 + 1e-9
          and P["count_err"].sum() == -lost_on_board,
          f"recall {s['R']:.3f} (expected {r:.3f}), precision {s['P']:.3f}, AP50 {s['AP50']:.3f} (expected about {np.mean(REC <= r):.3f}), "
          f"board count {P['count_err'].sum()} (expected {-lost_on_board})")
    strata, seqs = [f["image"]["phase"] for f in fr], np.array([f["image"]["seq"] for f in fr])
    Wf, Ws = bootstrap_weights(strata, None, 500, rng), bootstrap_weights(strata, seqs, 500, rng)
    lo, hi = ci95([scores(P, w)["R"] for w in Wf])
    check("bootstrap", all((W[:, np.array(strata) == ph].sum(1) == strata.count(ph)).all() for W in (Wf, Ws) for ph in set(strata))
          and lo <= s["R"] <= hi and lo < hi and all((Ws[:, seqs == q] == Ws[:, seqs == q][:, :1]).all() for q in set(seqs.tolist())),
          f"every resample keeps the number of frames per light phase, recall interval [{lo:.3f}, {hi:.3f}] contains {s['R']:.3f}, sequences stay whole")

    discs = []
    for im in images:
        taken = np.zeros((im["height"], im["width"]), np.uint8)
        for x in anns:
            if x["image_id"] == im["id"]:
                taken |= M.decode(x["segmentation"])
        taken = cv2.dilate(taken, np.ones((31, 31), np.uint8))
        free = [(x, y) for y in range(12, im["height"] - 12, 24) for x in range(12, im["width"] - 12, 24) if not taken[y, x]]
        for k in rng.permutation(len(free))[:5]:
            m = np.zeros(taken.shape, np.uint8); cv2.circle(m, free[k], 9, 1, -1)
            discs.append({"image_id": im["id"], "score": 0.1, "segmentation": rle(m)})
    discs_on_board = sum(on_board(p["segmentation"], polys[p["image_id"]]) for p in discs)
    fr, P, s = run(perfect + discs, 0.05)
    p_exp = len(bees) / (len(bees) + len(discs))
    check("false alarms on free background", one(s["AP50"]) and one(s["R"]) and np.isclose(s["P"], p_exp) and P["count_err"].sum() == discs_on_board
          and one(scores(pool(fr, 0.5))["P"]),
          f"{len(discs)} low-score discs: precision {s['P']:.3f} (expected {p_exp:.3f}), AP50 {s['AP50']:.3f} (stays 1: they rank last), "
          f"board count +{P['count_err'].sum()} (expected +{discs_on_board}); above their score precision is 1")

    fr, P, s = run(perfect + [det(x, 0.99) for x in vague], 0.0)
    n_ign = int(sum(f["ign"].sum() for f in fr))
    check("detections in ignore regions", one(s["AP50"]) and one(s["P"]) and one(s["R"]) and n_ign == len(vague) and not P["count_err"].any(),
          f"{n_ign} of {len(vague)} region-shaped detections ignored, scores unchanged (AP50 {s['AP50']:.3f}, precision {s['P']:.3f})")

    shifted = []
    for p in perfect:
        m = M.decode(p["segmentation"]); m2 = np.zeros_like(m); m2[:, 2:] = m[:, :-2]
        if m2.any():
            shifted.append(dict(p, segmentation=rle(m2)))
    fr, P, s = run(shifted, 0.0)
    check("all masks shifted by 2 px", s["AP50"] > 0.98 and 0.4 < s["AP50:95"] < 0.95 and np.median(P["iou"]) < 1,
          f"AP50 {s['AP50']:.3f} (stays high), AP50:95 {s['AP50:95']:.3f} (drops), median IoU {np.median(P['iou']):.3f}")

    src = ROOT / "data/labelling_v1.2/round1"   # current labels (source of truth)
    preds, frames_h, anns_h, moved = predictions_from_labels(src, images, anns, gt["info"]["opening_kernel"])
    P = pool(match(frames_h, anns_h, preds), 0.0); s = scores(P)
    check("label folder as predictions", len(frames_h) == len(images) and one(s["F1"]) and moved == 0 and not P["count_err"].any(),
          f"{len(frames_h)} label files re-converted: F1 {s['F1']:.3f}, {moved} bees moved to ignore, count errors all 0: {not P['count_err'].any()}")

    bee = np.zeros((40, 80), bool); bee[10:30, 10:50] = True                       # 20 x 40 px
    left, right, most = np.zeros_like(bee), np.zeros_like(bee), np.zeros_like(bee)
    left[:, :25], right[:, 35:], most[:, :30] = True, True, True                   # cover 37.5 %, 37.5 %, 50 % of the bee
    check("second labelling's crowd/unsure rule", not lies_in_region(bee, [left, right]) and lies_in_region(bee, [left, most]) and not lies_in_region(bee, []),
          "a bee counts as 'no claim' only if one single region covers at least half of it")
    sys.exit(0 if all(ok_all) else "Self-test FAILED")


if a.self_test:
    self_test()

# ---------------------------------------------------------------- load and match
moved = other = 0
info = {}
if a.pred.is_dir():
    if a.compare:
        sys.exit("Stopped: --compare needs two prediction files")
    preds, images, anns, moved = predictions_from_labels(a.pred, images, anns, gt["info"]["opening_kernel"])
    if not images:
        sys.exit(f"Stopped: no label file in {a.pred} belongs to a {a.split} frame")
else:
    preds, info, other = load_predictions(a.pred, images)
frames = match(images, anns, preds)
frames_b = match(images, anns, load_predictions(a.compare, images)[0]) if a.compare else None
n_scores = len({p["score"] for p in preds})
ranked = n_scores > 1                                   # one score for everything = no ranking, so no AP
conf = a.conf if a.conf is not None else best_f1_conf(pool(frames, 0.0))
conf_b = best_f1_conf(pool(frames_b, 0.0)) if frames_b else None   # B at its own best-F1 point, so the F1 difference is fair
warn = []
for tag, frs in ((name, frames), (a.compare.stem if a.compare else "", frames_b)):
    empty = [f["image"]["file_name"] for f in frs or [] if not len(f["score"])]
    if empty:
        warn.append(f"**Check:** {tag} has no detection in {len(empty)} of {len(frs)} frames ({', '.join(empty[:3])}{' ...' if len(empty) > 3 else ''}); "
                    "they are scored as 'found nothing'. A file that covers only part of the split gives wrong scores.")
if ranked and n_scores < 0.9 * len(preds):
    warn.append(f"**Check:** only {n_scores} different scores for {len(preds)} detections (rounded?). AP depends on their order; export full precision.")

# ---------------------------------------------------------------- score every subgroup
groups = {}
for rec in sorted({f["image"]["rec"] for f in frames}):
    of_rec = [i for i, f in enumerate(frames) if f["image"]["rec"] == rec]
    phases = sorted({frames[i]["image"]["phase"] for i in of_rec})
    if len(phases) > 1:
        groups[f"{rec} all"] = of_rec
    for ph in phases:
        groups[str(rec) if ph == str(rec) else f"{rec} {ph}"] = [i for i in of_rec if frames[i]["image"]["phase"] == ph]

rng = np.random.default_rng(a.seed)
res, boot, pr_rows = {}, {}, []
for label, idx in groups.items():
    fr = [frames[i] for i in idx]
    strata, seqs = [f["image"]["phase"] for f in fr], [f["image"]["seq"] for f in fr]
    P = pool(fr, conf)
    Wf, Ws = bootstrap_weights(strata, None, a.boot, rng), bootstrap_weights(strata, seqs, a.boot, rng)
    point, bf, bs = scores(P), [scores(P, w) for w in Wf], [scores(P, w) for w in Ws]
    tp, fp = int(P["tp"][0][P["keep"]].sum()), int(P["fp"][0][P["keep"]].sum())
    r = {"frames": len(fr), "sequences": len(set(seqs)), "bees": int(P["npos"].sum()), "tp": tp, "fp": fp, "fn": int(P["npos"].sum()) - tp,
         "iou_median": float(np.median(P["iou"])) if len(P["iou"]) else None,
         "iou_p10": float(np.percentile(P["iou"], 10)) if len(P["iou"]) else None,
         "board_bees_median": float(np.median([f["gt_board"] for f in fr])), "count_abs_err_max": int(np.abs(P["count_err"]).max())}
    for k in METRICS:
        r[k] = {"value": float(point[k]), "ci_frames": ci95([b[k] for b in bf]), "ci_sequences": ci95([b[k] for b in bs])}
    if frames_b:
        PB = pool([frames_b[i] for i in idx], conf_b)
        pb, bb = scores(PB), [scores(PB, w) for w in Wf]
        r["delta"] = {k: {"value": float(point[k] - pb[k]), "ci_frames": ci95([bf[j][k] - bb[j][k] for j in range(len(Wf))])}
                      for k in ("AP50", "AP50:95", "F1", "P", "R")}
        r["conf_b"] = float(conf_b)
    res[label] = r
    boot[label] = {(k, by): np.array([b[k] for b in bb]) for k in ("AP50", "F1") for by, bb in (("frames", bf), ("sequences", bs))}
    ctp, cfp = np.cumsum(P["tp"][0]), np.cumsum(P["fp"][0])
    for j in np.flatnonzero(np.r_[P["score"][1:] != P["score"][:-1], True]) if len(P["score"]) else []:
        pr_rows.append([label, f"{P['score'][j]:.5f}", f"{ctp[j] / P['npos'].sum():.5f}", f"{ctp[j] / (ctp[j] + cfp[j]):.5f}"])

# generalisation gap: recording 2123 minus 2125 (different frames, so the two bootstraps are independent)
gap = None
g23 = next((g for g in res if g == "2123 all"), next((g for g in res if g.startswith("2123")), None))
if g23 and "2125" in res:
    gap = {k: {"value": res[g23][k]["value"] - res["2125"][k]["value"], "of": g23,
               "ci_frames": ci95(boot[g23][k, "frames"] - boot["2125"][k, "frames"]),
               "ci_sequences": ci95(boot[g23][k, "sequences"] - boot["2125"][k, "sequences"])} for k in ("AP50", "F1")}

# ---------------------------------------------------------------- report
f3 = lambda m: f"{m['value']:.3f} [{m['ci_frames'][0]:.3f}, {m['ci_frames'][1]:.3f}]"
n_ign = int(sum((f["ign"] & (f["score"] >= conf)).sum() for f in frames))
R = [f"# Level-1 mask scores - {name} on {a.split}", "",
     f"Written by `scripts/22_eval_masks.py` on {datetime.now():%d.%m.%Y}. Predictions: `{rel(a.pred)}`"
     + (f" ({json.dumps(info)})" if info else "") + f". Labels: `{rel(GT_FILE)}`.",
     f"Positive class = bee. Values are `score [95 % bootstrap interval]`: {a.boot} resamples of whole frames inside each light phase, seed {a.seed}. "
     "With only a few frames per phase such intervals come out somewhat too narrow.",
     ("Operating point: every sure bee of the second labelling counts (hand labels have no confidence); " if a.pred.is_dir() else
      f"Operating point: confidence >= {conf!r} ({'given' if a.conf is not None else 'best F1 on these frames, so slightly optimistic here'}); ")
     + "a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.",
     f"Ignore regions (bee_crowd, unsure): {n_ign} detections there count neither right nor wrong."
     + (f" Detections of other classes dropped: {other}." if other else "")
     + (f" Second labelling: {moved} first-labelling bees lie in its crowd/unsure regions and are ignored too." if a.pred.is_dir() else ""), ""]
R += [w for x in warn for w in (x, "")]
if not ranked:
    R += ["All detections share one confidence value (hand labels, or nothing to rank), so AP is not reported.", ""]
R += ["## Detection quality", "", "| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |", "|---|---|---|---|---|"]
R += [f"| {g} | {r['frames']} ({r['sequences']}) | {r['bees']} | {f3(r['AP50']) if ranked else '-'} | {f3(r['AP50:95']) if ranked else '-'} |" for g, r in res.items()]
R += ["", "## At the operating point", "", "| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |", "|---|---|---|---|---|---|"]
R += [f"| {g} | {f3(r['P'])} | {f3(r['R'])} | {f3(r['F1'])} | {r['tp']} / {r['fp']} / {r['fn']} | "
      + (f"{r['iou_median']:.2f} ({r['iou_p10']:.2f})" if r["iou_median"] is not None else "-") + " |" for g, r in res.items()]
R += ["", "## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)", "",
      "| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |", "|---|---|---|---|---|"]
R += [f"| {g} | {r['board_bees_median']:.0f} | {r['count_err']['value']:+.1f} [{r['count_err']['ci_frames'][0]:+.1f}, {r['count_err']['ci_frames'][1]:+.1f}] | "
      f"{r['count_abs_err']['value']:.1f} [{r['count_abs_err']['ci_frames'][0]:.1f}, {r['count_abs_err']['ci_frames'][1]:.1f}] | {r['count_abs_err_max']} |" for g, r in res.items()]
R += ["", "## Sensitivity: resampling whole sequences instead of frames", "",
      "Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.", "",
      "| subgroup | sequences | AP50 interval | F1 interval |", "|---|---|---|---|"]
R += [f"| {g} | {r['sequences']} | " + (f"[{r['AP50']['ci_sequences'][0]:.3f}, {r['AP50']['ci_sequences'][1]:.3f}]" if ranked else "-")
      + f" | [{r['F1']['ci_sequences'][0]:.3f}, {r['F1']['ci_sequences'][1]:.3f}] |" for g, r in res.items()]
if gap:
    fg = lambda k, by: f"[{gap[k][by][0]:+.3f}, {gap[k][by][1]:+.3f}]"
    R += ["", f"## Gap between recordings ({g23} minus 2125)", "",
          f"AP50 {gap['AP50']['value']:+.3f} {fg('AP50', 'ci_frames')} (sequences resampled: {fg('AP50', 'ci_sequences')}), "
          f"F1 {gap['F1']['value']:+.3f} {fg('F1', 'ci_frames')} (sequences resampled: {fg('F1', 'ci_sequences')}). "
          "One unseen setup only: no claim about robustness in general."]
if frames_b:
    R += ["", f"## Paired difference: {name} minus {a.compare.stem}", "",
          "Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).", "",
          f"F1, precision and recall: each model at its own best-F1 point (B: confidence >= {conf_b:.3f}).", "",
          "| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |", "|---|---|---|---|---|---|"]
    dd = lambda r, k: f"{r['delta'][k]['value']:+.3f} [{r['delta'][k]['ci_frames'][0]:+.3f}, {r['delta'][k]['ci_frames'][1]:+.3f}]"
    R += [f"| {g} | " + " | ".join(dd(r, k) for k in ("AP50", "AP50:95", "F1", "P", "R")) + " |" for g, r in res.items()]
print("\n".join(R))

a.out.mkdir(parents=True, exist_ok=True)
(a.out / f"{stem}.md").write_text("\n".join(R) + "\n")
per_frame = [{"file": f["image"]["file_name"], "scored_bees": f["npos"], "labelled_on_board": f["gt_board"],
              "predicted_on_board": int((f["board"] & ~f["ign"] & (f["score"] >= conf)).sum()),
              "right": int((f["tp"][0] & (f["score"] >= conf)).sum()), "false_alarms": int((f["fp"][0] & (f["score"] >= conf)).sum())} for f in frames]
no_nan = lambda o: ({k: no_nan(v) for k, v in o.items()} if isinstance(o, dict) else [no_nan(v) for v in o] if isinstance(o, (list, tuple))
                    else None if isinstance(o, float) and np.isnan(o) else o)      # NaN is not valid JSON
(a.out / f"{stem}.json").write_text(json.dumps(no_nan(
    {"name": name, "split": a.split, "pred": rel(a.pred), "pred_info": info, "gt": rel(GT_FILE), "conf": conf,
     "conf_given": a.conf is not None, "boot": a.boot, "seed": a.seed, "has_scores": ranked, "ignored_detections": n_ign,
     "bees_moved_to_ignore": moved, "other_class_detections": other, "warnings": warn, "groups": res,
     "gap_2123_minus_2125": gap, "frames": per_frame}), indent=1))
with open(a.out / f"{stem}_pr.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["subgroup", "confidence", "recall", "precision"]] + pr_rows)
print(f"\nWrote {a.out / stem}.md, .json and _pr.csv")

if a.log:      # one row per training run and split (project rule: log every training run with config, split, seed, metrics)
    RUNS = ROOT / "reports/detector/runs.csv"
    ri = info.get("run_info", {}); ta = ri.get("train_args", {})
    top = res.get("2123 all") or next(iter(res.values()))
    ci = lambda k: top[k]["ci_frames"]
    row = {"date": f"{datetime.now():%Y-%m-%d}", "name": name, "scored_on": a.split, "labels": a.gt, "split_version": ri.get("split", "split_v1"),
           "model": ri.get("model", info.get("model", "")), "variant": ri.get("variant", ""), "train_frames": ri.get("n_train", ""),
           "seed": ta.get("seed", ""), "epochs_run": ri.get("epochs_run", ""), "imgsz": ta.get("imgsz", ""), "mask_ratio": ta.get("mask_ratio", ""),
           "batch": ta.get("batch", ""), "mosaic": ta.get("mosaic", ""), "rect": ta.get("rect", ""), "ultralytics": ri.get("ultralytics", info.get("ultralytics", "")),
           "gpu": ri.get("gpu", ""), "train_minutes": ri.get("train_minutes", ""), "conf": round(conf, 5),
           "AP50": round(top["AP50"]["value"], 4), "AP50_lo": round(ci("AP50")[0], 4), "AP50_hi": round(ci("AP50")[1], 4),
           "AP50_95": round(top["AP50:95"]["value"], 4), "F1": round(top["F1"]["value"], 4), "F1_lo": round(ci("F1")[0], 4), "F1_hi": round(ci("F1")[1], 4),
           "P": round(top["P"]["value"], 4), "R": round(top["R"]["value"], 4), "count_abs_err_median": top["count_abs_err"]["value"],
           **{f"AP50_{g.replace(' ', '_')}": round(r["AP50"]["value"], 4) for g, r in res.items() if g != "2123 all"},
           "report": rel(a.out / f"{stem}.md")}
    rows = list(csv.DictReader(RUNS.open())) if RUNS.exists() else []
    if any(r["name"] == name and r["scored_on"] == a.split and r["labels"] == a.gt for r in rows):
        print(f"Not logged: {name} on {a.split} is already in {rel(RUNS)}")
    else:
        cols = list(dict.fromkeys([k for r in rows for k in r] + list(row)))
        with RUNS.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows + [row])
        print(f"Logged in {rel(RUNS)}")
