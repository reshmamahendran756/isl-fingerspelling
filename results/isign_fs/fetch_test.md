# iSign clip fetch test (2026-12-17, laptop, home internet)

Plan A: HTTP range requests on the two Hugging Face part files (`tools/isign_fetch_clips.py`).

| Step | Result |
|---|---|
| Read the zip table of contents (from the end of part_ab) | 127,238 entries (incl. 1 folder), 57.9 GB zip; 15.0 MB fetched, 6-11 s (once 137 s after a timeout + retry) |
| Kept clips found in the zip | 7,682 of 7,682 (0 missing) |
| Size of the kept clips | 4,594,930,893 bytes = **4.59 GB** |
| `--limit 5`, 1 worker (first version) | 5 clips, 1.6 MB, 11.8 s = 2.4 s per clip, 0.14 MB/s (a 2nd 1 MB request per clip, fixed after this test) |
| `--limit 45 --workers 4` (40 new clips) | 40 clips in 35.7 s = 0.9 s per clip, **1.40 MB/s**; no extra bytes besides the 4 tables of contents |
| Clips readable by OpenCV | 45 of 45; 31/45 are 300×300 px, the rest ~650×720; 29.97 fps; mean 11.6 s |

Estimated full download at 1.4 MB/s: 4.59 GB / 1.4 MB/s ≈ 55 min (4 workers); more workers
may be faster. Disk: 78 GB free before, so the 15 GB guard is far away.

## Full download (2026-12-17)
| Run | Result |
|---|---|
| 14:16-14:29 and 14:29-15:36 (4 workers) | 6,985 clips; stopped early: a DNS outage at 15:35 made all 4 workers give up (bug, fixed in `ac82ff4`) |
| `--verify` | 6,985 good, 0 bad |
| 15:37-15:49 re-run | the missing 697 clips, 0 failed, 597.5 s, 0.64 MB/s |
| Final `--verify` | **7,682 good, 0 bad, 0 missing**; 4,638,190,639 bytes on disk |

Wall-clock time 14:16-15:49 ≈ 1 h 33 min for 4.59 GB (average ~0.8 MB/s, server speed varied
between ~0.6 and 2.1 MB/s). Video stats: `video_stats.json`.
