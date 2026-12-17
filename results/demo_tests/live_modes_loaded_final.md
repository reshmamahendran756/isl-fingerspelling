# Live recognition: overlay frames vs full frame rate (loaded_final)

3 test clips x 2 runs, CPU load: 12 busy processes. Written by `python -m tools.compare_live_modes`.

Frames per word: frames the recognised word was made from (full_rate: video frames of the
words that did not fall back). Delay: from the end of the word to the result.

| Mode | Results | Exact | CER | Frames per word | Live-stream frames | Median delay (ms) | Fell back (timeout) |
|---|---|---|---|---|---|---|---|
| full_rate | 6/6 | 4 | 0.1087 | 54.0 | 11.2 | 11456 | 3 |
| live_fps | 6/6 | 2 | 0.1739 | 14.2 | 14.2 | 649 | 0 |

| Clip | Mode | Run | Used | Reference | Predicted | Frames (live / video) | Delay (ms) |
|---|---|---|---|---|---|---|---|
| Azzs12Fapes_seg000 | live_fps | 0 | live_fps | raebareli | raebaeli | 16 / – | 1024 |
| Azzs12Fapes_seg000 | live_fps | 1 | live_fps | raebareli | raebareli | 19 / – | 606 |
| Azzs12Fapes_seg000 | full_rate | 0 | full_rate | raebareli | raebareli | 10 / 72 | 11358 |
| Azzs12Fapes_seg000 | full_rate | 1 | live_fps_fallback | raebareli | raearl | 13 / – | 11809 |
| hVk5kRmbmiE_seg004 | live_fps | 0 | live_fps | antigua | antigua | 17 / – | 927 |
| hVk5kRmbmiE_seg004 | live_fps | 1 | live_fps | antigua | antigu | 16 / – | 692 |
| hVk5kRmbmiE_seg004 | full_rate | 0 | live_fps_fallback | antigua | antigua | 15 / – | 11555 |
| hVk5kRmbmiE_seg004 | full_rate | 1 | live_fps_fallback | antigua | aniigu | 15 / – | 11846 |
| pjZl_1NeN4c_seg007 | live_fps | 0 | live_fps | pragyan | pgan | 9 / – | 398 |
| pjZl_1NeN4c_seg007 | live_fps | 1 | live_fps | pragyan | pugan | 8 / – | 492 |
| pjZl_1NeN4c_seg007 | full_rate | 0 | full_rate | pragyan | pragyan | 5 / 42 | 6826 |
| pjZl_1NeN4c_seg007 | full_rate | 1 | full_rate | pragyan | pragyan | 9 / 48 | 6478 |
