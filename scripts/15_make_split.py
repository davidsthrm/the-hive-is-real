"""Phase 2 step 5: time-block split and stratified frame sample (split v1).

Run:  python scripts/15_make_split.py
Output: splits/split_v1.json                 blocks, frame list, labelling rounds (versioned in Git)
        reports/dataset/split/frames_v1.csv   the same frame list as a table

Why time blocks: neighbouring frames are almost identical, so a frame-wise random split leaks test data into
training. One unused 30-s sequence lies between blocks of different splits as a buffer.
Train and validation come from rec 2123 only; test = two 2123 blocks (one per light phase) + all of rec 2125
(new setup, measures distribution shift). Test = 40 frames (changed 05.11. before any training, option B):
two per 2123 test sequence and one from each of 20 rec-2125 sequences, so each subgroup (2123 sunny, 2123 even,
2125) has about 650 bees, enough for roughly +-3-4 points precision. Train frames are stratified by light phase and crowding tercile
(scripts/13_crowding.py), at most one frame per sequence.
"""
import csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CROWD = {(int(r["rec"]), int(r["seq"]), int(r["frame"])): float(r["crowding"])
         for r in csv.DictReader(open(ROOT / "reports/dataset/split/crowding.csv"))}

R = lambda a, b: list(range(a, b + 1))
BLOCKS = {  # rec 2123, sequence numbers
    "train": R(15, 24) + R(36, 61) + R(73, 89),
    "val":   R(26, 28) + R(63, 65),
    "test":  R(30, 34) + R(67, 71),
    "buffer": [25, 29, 35, 62, 66, 72],
}
assert sorted(sum(BLOCKS.values(), [])) == R(15, 89)
phase = lambda s: "sunny" if s <= 35 else "even"
ALREADY = {(2123, 20, 900), (2123, 50, 900), (2123, 70, 900), (2125, 7, 900), (2125, 18, 900)}  # tool test

frames = []  # crowding None = not computed (test frames are not stratified by crowding)
def add(rec, seq, f, split, why):
    frames.append({"rec": rec, "seq": seq, "frame": f, "split": split, "phase": "2125" if rec == 2125 else phase(seq),
                   "crowding": CROWD.get((rec, seq, f)), "already_labelled": (rec, seq, f) in ALREADY, "why": why})

# test: two frames per 2123 test sequence (frame 900 + frame 100 or 1700 alternating, 13.3 s apart,
# as far apart as a 30-s sequence allows), one frame per rec-2125 sequence (seq 000 left out: camera set-up)
for i, s in enumerate(BLOCKS["test"]):
    add(2123, s, 900, "test", "test block")
    add(2123, s, 100 if i % 2 == 0 else 1700, "test", "test block, second frame (added 05.11., option B)")
for s in range(1, 21):
    add(2125, s, 900, "test", "rec 2125 = new setup" + ("" if s in (1, 3, 5, 7, 9, 11, 13, 15, 18, 20)
                                                       else " (added 05.11., option B)"))
# validation: two frames per val sequence, 20 s apart
for s in BLOCKS["val"]:
    for f in (300, 1500):
        add(2123, s, f, "val", "val block")
# train: 8 sunny + 32 even, crowding terciles filled evenly, sequences spread evenly in time
for ph, n, forced in (("sunny", 8, {20: 900}), ("even", 32, {50: 900})):
    seqs = [s for s in BLOCKS["train"] if phase(s) == ph]
    vals = [CROWD[(2123, s, f)] for s in seqs for f in (300, 900, 1500)]
    t1, t2 = np.percentile(vals, [100 / 3, 200 / 3])
    terc = lambda v: 0 if v < t1 else (1 if v < t2 else 2)
    pick = [seqs[int(round(i))] for i in np.linspace(0, len(seqs) - 1, n)]
    for s in forced:
        if s not in pick:  # replace the nearest picked sequence by the forced one
            pick[int(np.argmin([abs(p - s) for p in pick]))] = s
    count = [0, 0, 0]
    for s in sorted(pick):
        if s in forced:
            f = forced[s]
        else:  # candidate frame in the least filled crowding tercile
            f = min((300, 900, 1500), key=lambda f: (count[terc(CROWD[(2123, s, f)])], f))
        count[terc(CROWD[(2123, s, f)])] += 1
        add(2123, s, f, "train", f"{ph}, crowding tercile {terc(CROWD[(2123, s, f)]) + 1}/3")
    print(ph, "train frames per crowding tercile (low, mid, high):", count)

# labelling rounds: round 1 = test + val + 10 train frames by hand (SAM only, no trained model);
# round 2 = remaining train frames, pre-labelled by a first model, reviewed by hand
train = [r for r in frames if r["split"] == "train"]
r1_train = {(r["rec"], r["seq"]) for r in train if r["already_labelled"]}
for r in train[::4]:
    if len(r1_train) >= 10: break
    r1_train.add((r["rec"], r["seq"]))
for r in frames:
    r["round"] = 1 if r["split"] != "train" or (r["rec"], r["seq"]) in r1_train else 2
    r["file"] = f"rec{r['rec']}_seq{r['seq']:03d}_f{r['frame']:04d}.png"

split = {
    "version": 1, "date": "2026-11-05", "policy": "docs/archive/annotation_policy_v1.md", "roi": "roi.json v1",
    "labelling_image": "board strip of the full-resolution frame: rec 2123 y 700-1100, rec 2125 y 680-1120 (x 0-1079)",
    "blocks_rec2123": BLOCKS, "rec2125": "all sequences = test (seq 000 frames 0-600 excluded: camera set-up)",
    "tracking_ground_truth_clips": [
        {"rec": 2123, "seqs": [70, 71], "why": "test block, even light, most board cells occupied >= 30 s (29)"},
        {"rec": 2125, "seqs": [7, 8], "why": "most board cells occupied >= 30 s (30), 2 cells for the full 60 s"}],
    "test_size_note": "40 test frames (option B, 05.11.): sized by the precision needed per subgroup; report all scores with a bootstrap over frames",
    "rounds": {"1": "by hand with SAM (test, val, 10 train frames)", "2": "pre-labelled by a first model, reviewed by hand"},
    "frames": frames,
}
(ROOT / "splits").mkdir(exist_ok=True)
(ROOT / "splits/split_v1.json").write_text(json.dumps(split, indent=1))
with open(ROOT / "reports/dataset/split/frames_v1.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(frames[0])); w.writeheader(); w.writerows(frames)
from collections import Counter
print("frames per split:", dict(Counter(r["split"] for r in frames)))
print("per round:", dict(Counter(r["round"] for r in frames)), " already labelled:", sum(r["already_labelled"] for r in frames))
print("per split and phase:", dict(Counter((r["split"], r["phase"]) for r in frames)))
