# The story of the project

How *Die Türsteher* came about, in the order it happened: what was tried, what worked, what didn't, and what I learned. Numbers are the final ones (decision 115) unless marked as first-test numbers. Every number with its interval and source: [results/README.md](results/README.md). Why each choice was made: [decisions.md](decisions.md).

## 1. The question

A hive entrance is a window into the colony that doesn't require opening the hive. Most bees cross the landing board in a second or two; some stay. Guards, fanners and the defence after robbing all show up the same way: more bees staying longer (Moore et al. 1987; Couvillon et al. 2008; Sledevič et al. 2025). The work I found on hive entrances counts flights in and out or classifies behaviour. None of it measures how long each bee stays.

So the project measures **time, not behaviour**: how long does every bee stay on the board, and what share of arriving bees lingers rather than passes? That gives a beekeeper one number per recording and per 5-minute window, with an interval. The 5-minute window fits the guards' reaction time to robbing, which is under 15 minutes (Couvillon et al. 2008).

## 2. Data and split

Two hive-entrance recordings from *thehiveisreal* (Schutera 2026), portrait 1080 × 1920 at 59.94 fps. **2123** is crowded (about 90 bees on the board at once); **2125** is a different setup with the camera closer and about 40 bees. 2125 is test-only: it never informs a decision, so it measures how far the system carries to a setup it has never seen.

2123 is split into **time blocks with a 30-second buffer** between roles (train / val / test), not into random frames. Neighbouring frames are near-copies, so a random split would leak test frames into training.

## 3. Labels

92 frames (40 train, 12 val, 40 test) with **5,851 bee masks**, drawn in X-AnyLabeling with SAM 2.1 under a written annotation policy (v1.2). The policy covers what a mask includes, what to do with bees that can't be told apart in a cluster (`bee_crowd` regions, ignored in scoring), and flags for unsure and flying bees. The second labelling round was pre-labelled by an early model and corrected by hand, **in train only**: model pre-labels in val or test would make the answer key inherit the model's errors.

After the first round, every frame was re-exported with a pinned video decoder: the first exports differed slightly in colour from the decoded video the pipeline runs on, and a detector should train on the pixels it will see. The labels carried over unchanged.

Two val frames were labelled a second time, blind: F1 0.968 between my two passes. That is the human ceiling the detector is measured against.

## 4. Finding bees

First a **non-learning baseline**: background subtraction plus blob splitting. AP50 0.69 on the 2123 test frames, but 0.30 on 2125. Bees that sit still melt into the background, and those are exactly the lingering ones.

Then **YOLO26s-seg**, fine-tuned on Kaggle on the 40 train frames: mask AP50 **0.983** on 2123 test and **0.974** on 2125 test. The gap is +0.009 [−0.006, +0.023], so what was learned carries to the new setup where the hand-tuned rules didn't. On val it reaches F1 0.962 against the human 0.968. A learning curve (10 → 20 → 40 frames: 0.971 → 0.978 → 0.984) showed more frames would barely help, so the labelling time went into tracking instead. Twelve other variants (other sizes and generations, crowd as a class, external pre-training, box models) and zero-shot SAM 3 didn't beat it beyond the spread between seeds.

**Finding bees was solved early. Following them was the real problem.**

## 5. Following bees

Default ByteTrack on 30 seconds of 2123 produced **1,438 track IDs for about 98 bees**. To improve anything, I needed ground truth for stays, not just frames. So I built a small local click tool and followed bees by hand under a frozen protocol, without any model output shown. In total that was 873 bees and 253 bee-minutes, about 8.8 hours of clicking.

What followed:
- **Tracker search:** 456 runs of 7 trackers on the val clip. The best ones were within noise of each other; ByteTrack kept the stays whole.
- **Stitching:** pieces of the same bee are joined offline when one ends and another starts within 1 s and 20 px. ByteTrack plus stitching is **P1**, the product pipeline.
- **Why bees are lost:** one bee walks *over* another and the camera sees only the top one. 87 % of identity losses happen within one second after an occlusion.
- **Learned identity and links:** a triplet-loss identity network trained on hand-followed train bees, a link model trained partly on yes/no answers I gave to its most uncertain pairs (active learning), and CoTracker3 as a point tracker. All tied with P1 or lost to it under a rule fixed beforehand, so the simpler pipeline stayed.

P1 follows 40 % of the hand-clicked val bees with one track for at least 80 % of their stay (33 % and 37 % on the test clips). A second blind click pass of the same 10 seconds shows how hard this is even for a human. Bees that are rarely hidden: human 92 %, model 79 %. Often hidden: human 65 %, model 26 %.

## 6. From tracks to a share: survival analysis

When a track breaks, the stay isn't over: the bee was there **at least** that long. Survival analysis is built for this kind of censored data. Kaplan–Meier counts a censored bee while it is seen and then drops it, without counting it as gone.

The durations of all arrivals fit **two processes**: passing (mean about 1.6 s) and lingering (mean about 72 s). The threshold **τ** is where a stay is equally likely to come from either process, so it misclassifies the fewest stays. The share of lingering arrivals is the Kaplan–Meier estimate S(τ).

The single best piece of evidence for the method is a naive version that treats every track end as the end of the stay. It puts the val share of lingering bees at **18 %** instead of the hand-clicked **92 %**: every broken track becomes a short "passer-by". Censoring, not better tracking, is what makes the share right.

## 7. The test, and the mistake it found

Before the test everything was frozen (weights, settings, τ, code commit, with checksums), and the test ran once on 25.11. through a gate that logs every access.

The detector held up. The share of lingering bees did not: it was off by **−24 points on the 2123 test clip and +14 on 2125** (first-test numbers). Errors with opposite signs on two clips point to something systematic, not noise.

An audit on val and train data, without opening the test files, found the cause. The rule that typed a track end near the entrance slit as "entered the hive" used a strip only 0.63 bee lengths deep, and it had never been calibrated. Hand-followed bees actually vanish at a median of 1.07 bee lengths. So track breaks just below the slit were counted as bees going in: short, finished stays that pulled 2123 down, while in 2125 the strip rarely fired and left most stays censored.

The fix came under time pressure, the day before the presentation:
- slit band recalibrated to 1.5 bee lengths on hand-followed entries
- a fragment rule: a break followed by a new piece within 1 s and 1 bee length is censored, not a new arrival
- a front-edge band, then τ refitted on non-test data (4.5 s)

The test clips were then scored again. **These numbers are not a blind test**, and they are labelled that way; the first test stays on record unchanged ([test_results.md](results/test_results.md)).

## 8. Where it ended

- **77 % [75–79 %] of 3,591 arriving bees** in 2123 stay longer than τ = 4.5 s; 74–83 % per 5-minute window, no trend. In 2125: 81 % [75–86 %] of 538.
- On the hand-clicked clips the share is off by −9 (val), −14 (test 2123) and +3 points (test 2125); the lingering verdict per stay reaches F1 0.69 / 0.66 / 0.76.
- 73 % (2123) and 83 % (2125) of arrivals are censored. That is the main limitation, and it comes from bees hidden under other bees.
- One unseen setup only, so no claim of general robustness.

## 9. What I learned

1. **The rule that decides when an observation ends matters more than the tracker.** On the same tracks, the 2123 share moved from 0.43 to 0.64 just by changing that rule (at the old τ of 12 s). Calibrate every such rule on hand-clicked data before the test, not after.
2. **A test can be useful even when it hurts.** Opposite errors on two clips were the clue. Keeping the first result on record and labelling the rescored one is what keeps the numbers honest.
3. **Better data before better models.** The detector was good after 40 frames; twelve fancier variants didn't beat it. The time was better spent on ground truth for stays.
4. **Simple wins ties.** Identity networks, learned linking and point tracking all tied or lost. When nothing is clearly better, the simpler pipeline is easier to trust and to maintain.
5. **Ground truth is a choice.** Clicking the same 10 seconds twice showed that I disagree with myself on hidden bees, so part of the model's gap is the task, not the model.

**What would come next:** label bees inside clusters one by one, label slit entries and exits, and use marked bees (RFID) as ground truth for identity. More hives and more days come before any claim of robustness.
