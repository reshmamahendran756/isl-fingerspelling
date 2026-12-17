# Live recognition: overlay frames vs full frame rate (idle_final)

3 test clips x 2 runs, CPU load: 0 busy processes. Written by `python -m tools.compare_live_modes`.

Frames per word: frames the recognised word was made from (full_rate: video frames of the
words that did not fall back). Delay: from the end of the word to the result.

| Mode | Results | Exact | CER | Frames per word | Live-stream frames | Median delay (ms) | Fell back (timeout) |
|---|---|---|---|---|---|---|---|
| full_rate | 6/6 | 5 | 0.0217 | 84.0 | 38.0 | 3434 | 0 |
| live_fps | 6/6 | 4 | 0.0435 | 39.8 | 39.8 | 128 | 0 |

| Clip | Mode | Run | Used | Reference | Predicted | Frames (live / video) | Delay (ms) |
|---|---|---|---|---|---|---|---|
| Azzs12Fapes_seg000 | live_fps | 0 | live_fps | raebareli | raebareli | 40 / – | 127 |
| Azzs12Fapes_seg000 | live_fps | 1 | live_fps | raebareli | raebareli | 40 / – | 129 |
| Azzs12Fapes_seg000 | full_rate | 0 | full_rate | raebareli | raebareli | 38 / 83 | 3455 |
| Azzs12Fapes_seg000 | full_rate | 1 | full_rate | raebareli | raebarelit | 33 / 83 | 3414 |
| hVk5kRmbmiE_seg004 | live_fps | 0 | live_fps | antigua | antigua | 56 / – | 183 |
| hVk5kRmbmiE_seg004 | live_fps | 1 | live_fps | antigua | antigua | 55 / – | 175 |
| hVk5kRmbmiE_seg004 | full_rate | 0 | full_rate | antigua | antigua | 54 / 115 | 4806 |
| hVk5kRmbmiE_seg004 | full_rate | 1 | full_rate | antigua | antigua | 55 / 115 | 4620 |
| pjZl_1NeN4c_seg007 | live_fps | 0 | live_fps | pragyan | pragman | 24 / – | 77 |
| pjZl_1NeN4c_seg007 | live_fps | 1 | live_fps | pragyan | praguan | 24 / – | 78 |
| pjZl_1NeN4c_seg007 | full_rate | 0 | full_rate | pragyan | pragyan | 24 / 54 | 2661 |
| pjZl_1NeN4c_seg007 | full_rate | 1 | full_rate | pragyan | pragyan | 24 / 54 | 2597 |
