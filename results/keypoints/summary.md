# Does MediaPipe lose the hands when they touch? (ISL-FS keypoint quality)

All numbers are measured on all 1,308 ISL-FS videos (127,348 frames) with MediaPipe
Holistic 0.10.21, model complexity 1. Every number below is produced by
`python -m src.data.keypoint_report` and can be found in `numbers.md` or the csv files in
this folder.

## Short answer
**Partly yes.** The closer the two hands are, the more often MediaPipe loses one of them:
from about 3.5% of frames when the hands are clearly apart to about 22% when they are
closest. But touching is **not the only cause**: most lost frames happen at medium
distances, and the hand that is lost is mostly the **right** hand. Most gaps are short
(1-5 frames), so they can be filled in by interpolation.

## What we found, in simple words

**1. Hands are missing in about 6% of frames.**
- At least one hand missing: 6.28% of frames. Left hand: 1.63%. Right hand: 4.82%.
  Both at once: 0.17%.
- The body (pose) was found in every frame.
- Only 164 of the 1,308 videos have no missing hand at all.

**2. The closer the hands, the more often one is lost.**
We cannot measure the hand-to-hand distance from the hand model in a frame where a hand is
lost, so we use the pose model's own rough hand points (wrist, pinky, index and thumb of
each arm), which are found in every frame. Distance = the closest left/right pair, in
shoulder widths.

| How close are the hands? (shoulder widths) | Frames with a hand missing | Share of all frames | Share of all lost frames |
|---|---|---|---|
| under 0.1 (touching or almost) | 21.97% | 1.06% | 3.71% |
| 0.1 - 0.2 | 13.29% | 3.48% | 7.36% |
| 0.2 - 0.3 | 11.14% | 9.08% | 16.11% |
| 0.3 - 0.5 | 6.82% | 41.91% | 45.51% |
| 0.5 - 0.75 | 3.49% | 34.59% | 19.21% |
| 0.75 - 1.0 | 4.58% | 8.43% | 6.15% |
| over 1.0 | 8.39% | 1.45% | 1.94% |

So when the hands are closest, a hand is lost about **6 times as often** as when they are
clearly apart (21.97% vs 3.49%). The wrist-to-wrist distance shows the same pattern: 17.08%
missing when the wrists are less than half a shoulder width apart, against 5.62% otherwise
(about 3 times as often).

**3. But touching explains only part of the losses.**
- Very close frames are rare. Frames closer than 0.3 shoulder widths are 13.6% of all frames
  but hold 27.2% of the lost frames. The medium range (0.3-0.5) alone holds 45.5%.
- MediaPipe often *does* track touching hands: in 27.5% of the frames where both hands
  are found, the closest points of the two hands are less than 0.05 shoulder widths
  apart.
- In the overlay videos we see other causes too: **motion blur** when a hand moves fast
  between letters, and the **right fingers pointing at or resting on the left palm** while
  the wrists are still fairly far apart. The pose hand points are rough, so part of this
  "medium distance" loss is probably real contact that our distance cannot see.
- When the hands are far apart (over 1 shoulder width) losses go up again (8.39%), maybe
  because a hand then moves near the edge of the picture.

**4. The right hand is lost about 3 times as often as the left (4.82% vs 1.63%).**
In the overlays the lost hand is usually the active hand that points at or touches the
other palm. This is probably the dominant hand of these signers, but we have not measured
handedness per signer, so this is an observation, not a proven cause.

**5. Left and right sometimes get swapped when the hands are close.**
In 3,112 frames (2.44% of frames), a hand's wrist lies closer to the *other* arm's wrist
(pose model). 68.3% of these frames have the wrists less than half a shoulder width apart,
while only 5.8% of all frames do. So close or crossed hands mostly cause a left/right
mix-up (or a real crossing of the hands), not only a lost hand.

**6. Most gaps are short.**
- 4,498 gaps (runs of missing frames). 96.4% are 5 frames or shorter, and these short gaps
  cover 84.4% of all missing frames. The longest gap is 27 frames (about 0.9 s at 30 fps).
- So interpolating gaps of up to 5 frames (our plan) fills in most missing data; the rest
  needs the missing-hand mask and hand dropout in training.
- The first 3 frames of a clip are only slightly worse (7.08% vs 6.26%): MediaPipe
  warming up is not a big problem.

**7. It depends a lot on the signer.**

| Signer (official id) | Frames | Any hand missing |
|---|---|---|
| signer_00 | 54,572 | 8.13% |
| signer_01 | 22,415 | 3.96% |
| signer_02 | 50,361 | 5.32% |

(Updated 2026-12-15 to the official signer ids; before, with our clustering labels, the
table had S1-S3 plus a 7-segment group "S4" that turned out to be signer_00.)
signer_00 loses a hand twice as often as signer_01. Signing style matters, which is one more reason to
test on unseen signers.

**8. By letter (rough).** We have no frame-level letter labels, so each frame is given the
letter at the same position in the word. Worst letters: r 14.4%, q 10.7%, i 9.6%, m 8.6%,
h 8.6%. Best: l and p 2.2%, v 2.4%, f 3.0%, b 3.2%. Treat this as a hint only: the
position guess is crude, and x and q rest on very few frames (145 and 159). Full table:
`per_letter.csv`.

## What this means for our model
- Keep the missing-hand **mask** and use **gap interpolation (5 frames or fewer)**: it
  recovers most missing data.
- **Random hand dropout** in training should drop the right hand more often than the
  left, and more often when the hands are close, to look like real MediaPipe failures.
- Two-hand **interaction features** must cope with a hand that is missing exactly when the
  hands touch; the pose hand points (always present) can serve as a back-up.
- The **left/right swaps** near contact suggest our mirror augmentation and features should
  not rely too much on which hand is labelled "left".

## Files
`numbers.md` (all numbers), `per_signer.csv`, `per_letter.csv`, `per_video.csv`,
`wrist_distance.csv`, `pose_hand_distance.csv`, plots `pose_hand_distance.png`,
`wrist_distance.png`, `longest_gap_hist.png`, `per_letter.png`, and 10 overlay videos in
`overlays/` (5 random, 5 with the most missing hands; local only because they show faces).
