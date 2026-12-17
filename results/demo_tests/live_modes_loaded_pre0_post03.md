# Live recognition: overlay frames vs full frame rate (loaded_pre0_post03)

3 test clips x 2 runs, CPU load: 12 busy processes. Written by `python -m tools.compare_live_modes`.

| Mode | Results | Exact | CER | Frames per word | Live-stream frames | Median delay (ms) |
|---|---|---|---|---|---|---|
| full_rate | 4/6 | 4 | 0.0 | 70.5 | 9.0 | 42160 |
| live_fps | 6/6 | 1 | 0.2391 | 9.7 | 9.7 | 617 |

| Clip | Mode | Run | Reference | Predicted | Frames (live / video) | Delay (ms) |
|---|---|---|---|---|---|---|
| Azzs12Fapes_seg000 | live_fps | 0 | raebareli | raebarel | 13 / – | 710 |
| Azzs12Fapes_seg000 | live_fps | 1 | raebareli | ratbaree | 11 / – | 524 |
| Azzs12Fapes_seg000 | full_rate | 0 | raebareli | raebareli | 9 / 68 | 13051 |
| Azzs12Fapes_seg000 | full_rate | 1 | raebareli | raebareli | 9 / 71 | 35417 |
| hVk5kRmbmiE_seg004 | live_fps | 0 | antigua | antigua | 10 / – | 959 |
| hVk5kRmbmiE_seg004 | live_fps | 1 | antigua | anigua | 10 / – | 1709 |
| hVk5kRmbmiE_seg004 | full_rate | 0 | antigua | antigua | 12 / 99 | 48904 |
| hVk5kRmbmiE_seg004 | full_rate | 1 | antigua | None | None / – | None |
| pjZl_1NeN4c_seg007 | live_fps | 0 | pragyan | paan | 6 / – | 297 |
| pjZl_1NeN4c_seg007 | live_fps | 1 | pragyan | pagam | 8 / – | 466 |
| pjZl_1NeN4c_seg007 | full_rate | 0 | pragyan | None | None / – | None |
| pjZl_1NeN4c_seg007 | full_rate | 1 | pragyan | pragyan | 6 / 44 | 54260 |
