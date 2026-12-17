# Live recognition: overlay frames vs full frame rate (loaded_pad0)

3 test clips x 2 runs, CPU load: 12 busy processes. Written by `python -m tools.compare_live_modes`.

| Mode | Results | Exact | CER | Frames per word | Live-stream frames | Median delay (ms) |
|---|---|---|---|---|---|---|
| full_rate | 6/6 | 2 | 0.087 | 55.5 | 8.0 | 15430 |
| live_fps | 6/6 | 1 | 0.2609 | 10.7 | 10.7 | 833 |

| Clip | Mode | Run | Reference | Predicted | Frames (live / video) | Delay (ms) |
|---|---|---|---|---|---|---|
| Azzs12Fapes_seg000 | live_fps | 0 | raebareli | rabarli | 12 / – | 653 |
| Azzs12Fapes_seg000 | live_fps | 1 | raebareli | raebrl | 10 / – | 910 |
| Azzs12Fapes_seg000 | full_rate | 0 | raebareli | raebareli | 8 / 58 | 10983 |
| Azzs12Fapes_seg000 | full_rate | 1 | raebareli | raebareli | 9 / 66 | 14056 |
| hVk5kRmbmiE_seg004 | live_fps | 0 | antigua | antigu | 16 / – | 1091 |
| hVk5kRmbmiE_seg004 | live_fps | 1 | antigua | antigua | 14 / – | 1147 |
| hVk5kRmbmiE_seg004 | full_rate | 0 | antigua | antigu | 13 / 75 | 16804 |
| hVk5kRmbmiE_seg004 | full_rate | 1 | antigua | antigu | 8 / 70 | 34501 |
| pjZl_1NeN4c_seg007 | live_fps | 0 | pragyan | payn | 6 / – | 607 |
| pjZl_1NeN4c_seg007 | live_fps | 1 | pragyan | pyan | 6 / – | 757 |
| pjZl_1NeN4c_seg007 | full_rate | 0 | pragyan | pragya | 5 / 30 | 27308 |
| pjZl_1NeN4c_seg007 | full_rate | 1 | pragyan | pragya | 5 / 34 | 9854 |
