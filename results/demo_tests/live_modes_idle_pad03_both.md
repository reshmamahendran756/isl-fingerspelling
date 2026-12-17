# Live recognition: overlay frames vs full frame rate (idle_pad03_both)

3 test clips x 2 runs, CPU load: 0 busy processes. Written by `python -m tools.compare_live_modes`.

Frames per word: frames the recognised word was made from (full_rate: video frames of the
words that did not fall back). Delay: from the end of the word to the result.

| Mode | Results | Exact | CER | Frames per word | Live-stream frames | Median delay (ms) | Fell back (timeout) |
|---|---|---|---|---|---|---|---|
| full_rate | 6/6 | 4 | 0.0435 | 91.5 | 36.5 | 4383 | 0 |
| live_fps | 6/6 | 4 | 0.0435 | 36.0 | 36.0 | 136 | 0 |

| Clip | Mode | Run | Used | Reference | Predicted | Frames (live / video) | Delay (ms) |
|---|---|---|---|---|---|---|---|
| Azzs12Fapes_seg000 | live_fps | 0 | live_fps | raebareli | raebareli | 35 / – | 137 |
| Azzs12Fapes_seg000 | live_fps | 1 | live_fps | raebareli | raebareli | 34 / – | 136 |
| Azzs12Fapes_seg000 | full_rate | 0 | full_rate | raebareli | raebareli | 32 / 90 | 4267 |
| Azzs12Fapes_seg000 | full_rate | 1 | full_rate | raebareli | raebareli | 32 / 90 | 4500 |
| hVk5kRmbmiE_seg004 | live_fps | 0 | live_fps | antigua | antigua | 49 / – | 184 |
| hVk5kRmbmiE_seg004 | live_fps | 1 | live_fps | antigua | antiggua | 53 / – | 193 |
| hVk5kRmbmiE_seg004 | full_rate | 0 | full_rate | antigua | antigua | 54 / 121 | 4550 |
| hVk5kRmbmiE_seg004 | full_rate | 1 | full_rate | antigua | antigua | 54 / 124 | 4639 |
| pjZl_1NeN4c_seg007 | live_fps | 0 | live_fps | pragyan | praggan | 24 / – | 92 |
| pjZl_1NeN4c_seg007 | live_fps | 1 | live_fps | pragyan | pragyan | 21 / – | 84 |
| pjZl_1NeN4c_seg007 | full_rate | 0 | full_rate | pragyan | epragyan | 23 / 61 | 2761 |
| pjZl_1NeN4c_seg007 | full_rate | 1 | full_rate | pragyan | epragyan | 24 / 63 | 2764 |
