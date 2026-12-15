# Official ISL-FS files vs our data

Written by `python -m src.data.official_compare`. Official files: huggingface.co/datasets/kirandevraj/ISL-Fingerspelling (CSV/JSON only).

## 1. Segment ids (uids)

- `fingerspelling_annotations.csv`: 1308 uids; missing from ours 0, ours missing from it 0 -> MATCH
- `fingerspelling_annotations_updated.csv`: 1308 uids; missing from ours 0, ours missing from it 0 -> MATCH
- `split_info.csv`: 1308 uids; missing from ours 0, ours missing from it 0 -> MATCH
- `signer_split.csv`: 1308 uids; missing from ours 0, ours missing from it 0 -> MATCH
- `letter_annotations.csv`: 1308 uids; missing from ours 0, ours missing from it 0 -> MATCH
- `letter_timestamps.csv`: 1308 uids; missing from ours 0, ours missing from it 0 -> MATCH
- `letter_annotations.json`: 1308 uids -> MATCH
- our keypoint files: 1308 -> MATCH
- their original `fingerspelling_annotations.csv` is identical to the one we downloaded in Phase 1 (salik2610 copy): True

## 2. Signers: official (rows) vs our face clustering (columns)

Since 2026-12-15 every split uses the official ids (`data/splits/signer_labels.csv`); the clustering labels are kept in `data/splits/signer_labels_clustering.csv`. The clustering's small extra group 'S4' is NOT a 4th signer: it is signer_00.

Segments per pair (`signer_confusion.csv`):

```
signer_ours       S1   S2   S3  S4  total
signer_official                          
signer_00        537    0    0   7    544
signer_01          0  266    0   0    266
signer_02          0    2  496   0    498
total            537  268  496   7   1308
```

- signer_00 = mostly our S1 (537 of 544)
- signer_01 = mostly our S2 (266 of 266)
- signer_02 = mostly our S3 (496 of 498)
- segments where the official signer and the main matching label agree: 1299 / 1308
- segments that do not follow that mapping: 9 (`signer_disagreements.csv`)
- **agreement on the 1297 segments we use: 1288 / 1297 (99.3 %)**; the 9 disagreeing segments:

| uid | clustering | official |
|---|---|---|
| hLBwwBac2lk_seg000 | S4 | signer_00 |
| hLBwwBac2lk_seg001 | S4 | signer_00 |
| hLBwwBac2lk_seg002 | S4 | signer_00 |
| jm3Yzwi_Csw_seg000 | S2 | signer_02 |
| jm3Yzwi_Csw_seg001 | S2 | signer_02 |
| mImfkNz3pP8_seg000 | S4 | signer_00 |
| mImfkNz3pP8_seg001 | S4 | signer_00 |
| mImfkNz3pP8_seg002 | S4 | signer_00 |
| mImfkNz3pP8_seg003 | S4 | signer_00 |

For the paper: "Face clustering agreed with the official labels on 99.3% of segments."
- official split per signer: signer_00 -> train, signer_01 -> train, signer_02 -> test

## 3. Splits

- official `split_info.csv` vs ours: 1308 segments, 0 with a different split -> IDENTICAL
- our `standard.json`: train+val all official train: True; test all official test: True (sizes 994 / 101 / 202; official 1,104 / 204 minus the 11 digit segments)
- `letter_timestamps.csv` repeats both splits: standard_split agrees: True; signer_split agrees: True
- standard split (rows) vs signer split (columns):

```
split_signer    test  train
split_standard             
test              69    135
train            429    675
```

- new `data/splits/official_signer.json`: train 712 / val 89 / test 496 segments (official 810 / 498 minus digit segments; val = ~10% of the train source videos)

## 4. Transcripts: original vs updated

- 164 of 1308 segments have a different raw text (`changed_transcripts.csv`, every one listed)
- of these, 8 are digit segments that we drop anyway
- in the 156 segments we use: spaces only: 83, letters: 68, punctuation only (same after cleaning): 5
- changes per split (segments we use): train 130, test 26
- character edits after cleaning: 212 over 14642 characters of the original cleaned text, i.e. the old labels had a 'CER' of 1.45 % against the new ones
- the updated text is used from now on (`configs/base.yaml` data.annotations)

Every changed transcript (segments we use; cleaned text):

| uid | split | old | new | kind |
|---|---|---|---|---|
| vSuU9VmrWsc_seg000 | train | amit shah | amitshah | spaces only |
| vSuU9VmrWsc_seg001 | train | anganwadi | anangawdi | letters |
| vSuU9VmrWsc_seg002 | train | piyush goyal | piyush goya | letters |
| 0DeD2bZKyU4_seg004 | train | perumal periyerum | preumal periyerum | letters |
| KbkCJ0pvUq4_seg001 | train | polar votex | polar vortex | letters |
| kES_ZNjFKz8_seg001 | train | priyanka chopra jonas | priyanka chopra janos | letters |
| UGkKV6BwIsw_seg001 | train | jj colony | jjcolon | letters |
| UGkKV6BwIsw_seg002 | train | basant bhandari | basant bhandri | letters |
| Mp-V65vZbuE_seg001 | train | smriti irani | smriti iran | letters |
| ib9amTj-jVU_seg003 | train | legelela safaris | legelelasafaris | spaces only |
| rPEVSw1X6GE_seg006 | train | mayor of south bend | mayorofsbend | letters |
| rPEVSw1X6GE_seg012 | train | bernie sanders | bernie sanderns | letters |
| 6P8QhX5Ct_Q_seg001 | train | ram nath kovind | ramnathkovind | spaces only |
| 6P8QhX5Ct_Q_seg002 | train | rajiv gandhi khel | rajivgandhi | letters |
| 6P8QhX5Ct_Q_seg003 | train | award | ratna | letters |
| Hu6vY9QY0kQ_seg000 | train | national aviators guild | naviators guild | letters |
| WNg4vkMnQBQ_seg000 | train | mr sarbananda sonowal | mrsarbananda sonowal | spaces only |
| XIYVemtyOYQ_seg000 | train | prakash javadekar | prakash javaedkar | letters |
| tdo0OEPW9dE_seg000 | train | oxfordshire | oxshire | letters |
| YrNpgpusPJc_seg003 | train | atal bihari vajayee | atal bihari vajpayee | letters |
| 3bi7KNSxFuQ_seg003 | train | bill gate | billgate | spaces only |
| t-S4rdNOga8_seg001 | train | ameeta bhatia | ameet bhatia | letters |
| uSQlcebMpow_seg001 | train | omar abdullah | omkar abdullah | letters |
| 0xG_XhIVARk_seg002 | train | adil ahmad dar | adilahmad dar | spaces only |
| 0xG_XhIVARk_seg006 | train | kjs dhillon | kjsdhillon | spaces only |
| RUosVbUE51M_seg001 | train | human wall | humanwall | spaces only |
| 9T_BEkBowqE_seg001 | train | ram vilas paswan | ramvilas paswan | spaces only |
| PX8-5iT2fgU_seg004 | train | metuji | metjuii | letters |
| 4DhGy83DK_s_seg002 | train | s jaishankar | s jaishnankar | letters |
| JodoevpeyaU_seg000 | train | arman ali | armanali | spaces only |
| gqgdlJ7ojzE_seg000 | train | p chidambaram | p chidambaram | punctuation only (same after cleaning) |
| vOayzlLJkLY_seg000 | train | kiran bedi | kian bedi | letters |
| gyPNfKmWJwU_seg000 | train | amit shah | amitshah | spaces only |
| X3el5ECZLFc_seg001 | train | vidhana soudha | vindhana soudha | letters |
| X3el5ECZLFc_seg002 | train | hd kumaraswamy | hdkumaraswamy | spaces only |
| rcrNTVSx04c_seg001 | train | grand slam titles gst | grand slam titlesgst | spaces only |
| 6qEb7tqcFrE_seg002 | train | aman vihar | amanvihar | spaces only |
| Zd0XOmUy4EE_seg001 | train | abdul lathief jameel mohamed | abdul latheif jameel mohmed | letters |
| Zd0XOmUy4EE_seg002 | train | hd kumaraswamy | hd kumarasmy | letters |
| Zd0XOmUy4EE_seg003 | train | hd deve gowdha | hddeve gowadha | letters |
| ZVE_KjrY_po_seg000 | train | dhyan chand | dhyan chandd | letters |
| epYVatSd1Ww_seg001 | train | zoji la | zojila | spaces only |
| xvZylsg9EpY_seg002 | train | bailey banks biddle | bailey banks and biddle | letters |
| F9qGDEI3Xzk_seg000 | train | repo rate | reporate | spaces only |
| FK7alMJX24I_seg000 | train | aarey colony | aareycolony | spaces only |
| 06RDoDxrCiY_seg001 | train | amit shah | amitshah | spaces only |
| 06RDoDxrCiY_seg003 | train | akhhilesh yadav | akhilesh yadav | letters |
| URkrw04pgbw_seg000 | train | pawan kumar | pawankumar | spaces only |
| W_LjNlwlqSI_seg000 | train | meghpuraradosan | meghpura radosan | spaces only |
| zmmSiKlDOGE_seg000 | train | namo tv | namotv | spaces only |
| orOZSAYBP6o_seg000 | train | vibhav kothari | vaibhav kothari | letters |
| DF4fto_X1Y4_seg002 | train | mohd hashim | mohd hasham | letters |
| gcsKu4NtYEY_seg001 | train | adam savage | adamsavage | spaces only |
| h6WQJEyzW8E_seg000 | train | swachh bharat | swachh bahart | letters |
| Ui3rgxPvSGI_seg001 | train | unmanned aerial vechicle | unmanned aerial vehicle | letters |
| Ui3rgxPvSGI_seg005 | train | robotics | robotices | letters |
| 89DRLAodtpQ_seg000 | train | kay ivey | kayivey | spaces only |
| xJu8zrAqIwI_seg000 | train | khalid alfalih | khalid al falih | spaces only |
| iNFfJxWo40g_seg004 | train | rejion of murmansk | rejionofmurmansk | spaces only |
| gIEzQqh6Z_4_seg002 | train | goldman sachs | goldmansachs | spaces only |
| 9ooF4_GPrPY_seg000 | train | ashutosh pandey | asuhtosh pandey | letters |
| PCGHgHT-E0Y_seg000 | train | attari | attrai | letters |
| BA3plSm8PCY_seg000 | train | raj sivakumar | rajsivakumar | spaces only |
| Ego_4gK0zO8_seg001 | train | dale steyn | steyn | letters |
| Ego_4gK0zO8_seg002 | train | ab de villiers | abdevilliers | spaces only |
| cteY1cGdma8_seg001 | train | dr purushotham tahilramani | dr purushotham tahilramani | punctuation only (same after cleaning) |
| 7dpgdiIEOJU_seg000 | train | bay of bengal | bayofbengal | spaces only |
| 31xObQbhhFc_seg000 | train | peter siddle | peter sidle | letters |
| 0-l-i-sK9mc_seg000 | train | takshashila arcade | takshashilaarade | letters |
| 0-l-i-sK9mc_seg001 | train | deepak sapthaley | deeak sapathley | letters |
| 56ji-Guul8s_seg000 | train | rajiv gandhi | rajivgandhi | spaces only |
| GHjHGAQH9AA_seg001 | train | peter mukerjea | pter mukerjea | letters |
| 7BvdIDVWPUE_seg001 | train | nagaur | naguar | letters |
| 6TsqqzGlBSU_seg000 | train | data center | datacenter | spaces only |
| Ehrz2LHvPZs_seg002 | train | vinod rai | vinodrai | spaces only |
| b98HqoIOhio_seg001 | train | c anita | canita | spaces only |
| eyqLkKS5Qkw_seg001 | train | bonny island | bonnyisland | spaces only |
| aqvDCv3qhww_seg000 | train | global warming | globalwarming | spaces only |
| kwIaG4pZMDw_seg003 | train | amit shah | amitshah | spaces only |
| kwIaG4pZMDw_seg006 | train | rahul gandhi | rahulgandhi | spaces only |
| 9IxGZ0mv3UU_seg001 | train | suresh raina | sureshraina | spaces only |
| 2PD6WQLA63s_seg000 | train | birju salla | birju sala | letters |
| bgq_A5UEun0_seg001 | train | syed mushtaq ali | sayed mushtaq ali | letters |
| dex5L9bKzFc_seg000 | train | omung kumar | omungkumar | spaces only |
| _tQy9zQQ7lI_seg003 | train | raveesh kumar | raveeshkumar | spaces only |
| DmB7A2nTLWc_seg002 | train | pallav dynasty | palav dynasty | letters |
| LjivcT4ZVQ4_seg003 | train | stsebastian | stsebatian | letters |
| LjivcT4ZVQ4_seg004 | train | cinnamon grand | cinnamongrand | spaces only |
| LjivcT4ZVQ4_seg007 | train | dehiwala zoo | dehiwalazoo | spaces only |
| bQXimeAF4hw_seg000 | train | vikram lander | vikramlander | spaces only |
| 0Me7LI_VUfI_seg000 | train | dutee chand | dutee chnd | letters |
| vpZocsV63bc_seg003 | train | dr kailash | drkailash | spaces only |
| N8aBoRiTBEE_seg001 | train | godavri | godavari | letters |
| N8aBoRiTBEE_seg002 | train | ys jaganmohan | ys jagan mohan | spaces only |
| nq2Tyzfvn_4_seg000 | train | sungai nipah | sungainipah | spaces only |
| 9_edQ7-oj5k_seg000 | train | port of spain | portof spain | spaces only |
| CAmZwVMLvCU_seg001 | train | gulf of | gulfof | spaces only |
| jn-Tz3ClP5I_seg001 | train | bahadur singh | bahadursingh | spaces only |
| jn-Tz3ClP5I_seg003 | train | neeraj chopra | neerajchopra | spaces only |
| jn-Tz3ClP5I_seg004 | train | manjit singh | manjitsingh | spaces only |
| lXq2Od5xsHw_seg000 | train | dr reema lewis | drreema lewis | spaces only |
| 6CuGQk0YQqw_seg003 | train | emmanuel macron | emmanuelmacron | spaces only |
| lSOPHRlnuRs_seg000 | train | shariq plasticwala | shariq plasticwal | letters |
| jb38Z85P6H8_seg000 | train | jb bhoria | jbbhoria | spaces only |
| KPw4xi3IZ5w_seg002 | train | nursultan | nursultan | punctuation only (same after cleaning) |
| qA5b27t7YmE_seg005 | train | shivpal yadav | shivpalyadav | spaces only |
| -PhrTpyInGs_seg001 | train | vikram | vikam | letters |
| Xmm9ZyMy12g_seg005 | train | vagi | vagir | letters |
| Xmm9ZyMy12g_seg007 | train | sindhushastra | sindhushtra | letters |
| IsCH1dRobxg_seg000 | train | super app | superapp | spaces only |
| FhSUV03SAw8_seg000 | train | i s kundan | is kundan | spaces only |
| FhSUV03SAw8_seg004 | train | dr arjun chaudhary | dr arjun chaudhary | punctuation only (same after cleaning) |
| 5MaYOJ4Lwe4_seg001 | train | m f dastoor | mf dastoor | spaces only |
| 56gRQKtViMY_seg000 | train | lashkaretaiba | lashkare taiba | spaces only |
| eBj_HUu0CNw_seg000 | train | fattah al burhan | fatah al burhan | letters |
| eBj_HUu0CNw_seg003 | train | antonio guterres | antonia guterres | letters |
| domxFHfaaVc_seg000 | train | sunny deol | sunnydeol | spaces only |
| domxFHfaaVc_seg006 | train | vinod khanna | vinodkhanna | spaces only |
| domxFHfaaVc_seg007 | train | ravi kishan | ravikishan | spaces only |
| domxFHfaaVc_seg009 | train | hansraj hans | hansrajhans | spaces only |
| domxFHfaaVc_seg010 | train | jaya prada | jayaprada | spaces only |
| 9Ggh0qEfc04_seg000 | train | charmi pasad | charmi prasad | letters |
| ZmVd0Mpecgg_seg002 | train | satish dhawan space | satishdhawan space | spaces only |
| EGnlaeWpjts_seg000 | train | jal shakti abhiyan | jal shaktai abhiyan | letters |
| 5xr6HCDpex4_seg003 | train | vijayawada signhal | vjayawada singhal | letters |
| dS4n6pqY-c4_seg000 | train | k chandrashekhar rao | k chandrashekar rao | letters |
| V2BccXsiwBc_seg000 | train | manohar parrikar | manoharparrikar | spaces only |
| 3IIsAvCVGa4_seg000 | train | deepinder goyal | deepindr goyal | letters |
| R8D3KBtKboo_seg002 | train | saurabh chaudhary | saurabh chaudary | letters |
| NKorLR3nujw_seg007 | train | moon moon sen | moon moonsen | spaces only |
| ARE80MIRHhQ_seg000 | test | sardar patel | sardar pate | letters |
| aJguVSxT3w0_seg000 | test | vg siddhartha | v g siddhartha | spaces only |
| aJguVSxT3w0_seg001 | test | kaula lumpur | klalumpur | letters |
| aJguVSxT3w0_seg004 | test | hoige bazaar | hoiege bazaar | letters |
| 6ul9HI4Kx2k_seg000 | test | himanta biswa sharma | himanta biswa sarma | letters |
| IgSlq2t9dMg_seg001 | test | subramian balraj | subramiam balraj | letters |
| eaNUKzchSqQ_seg002 | test | arman ali | armanali | spaces only |
| jKDKch-7jg4_seg000 | test | rakesh wadhwawan | rakesh wadhawan | letters |
| gaEzTP1yfms_seg000 | test | kamal nath | kamalnath | spaces only |
| walDjhbjypo_seg000 | test | mp poonam mahajan | mppoonam mahajan | spaces only |
| 4PoI7IMEJuM_seg002 | test | cm pinarayi vijayan | cmpinarayi vijayan | spaces only |
| 3WiYRvOPE3o_seg000 | test | m kamalathal | mkamalathal | spaces only |
| wDKzKAMebhg_seg000 | test | ramesh pawar | rameshpawar | spaces only |
| g1oog5E2p1I_seg000 | test | ness wadia | nesswadia | spaces only |
| g1oog5E2p1I_seg001 | test | nusli wadia | nusliwadia | spaces only |
| k4-HKYojujU_seg003 | test | jk lone | jklone | spaces only |
| Rh2cC680aK0_seg000 | test | the telegraph act | thetelegraphact | spaces only |
| nBnfh2Pb2kw_seg001 | test | dr arvind kumar | dr arvind kumar | punctuation only (same after cleaning) |
| 78N0PfQqC4U_seg001 | test | sunil gavaskar | sunilgavaskar | spaces only |
| _XbnM1OsxxE_seg001 | test | will connolly | willconnolly | spaces only |
| pZZyeEllm8c_seg000 | test | ranjit kumar | ranjitkumar | spaces only |
| 0tAnNTbFYl4_seg001 | test | kyrgyzstan | kyrgystan | letters |
| 7G3B_lbpLJI_seg000 | test | dr priyanka reddy | drpriyanka reddy | spaces only |
| 94pSo75fZrM_seg000 | test | chandrasekhar rao | chandrakhar rao | letters |
| oKljSloEKAU_seg000 | test | kamala mills | kamalamills | spaces only |
| 1RFhDPEM6UU_seg000 | test | pimparipada | pimparpada | letters |

## 5. Frame-level letter labels vs our keypoint files

- segments: 1308; letter instances: 14685
- letters joined = updated transcript: 1308 / 1308
- a letter ends after our last keypoint frame: 1 segments
- annotation stops before our last frame: 83 segments (median 1, max 38 unlabelled frames; they get the 'ignore' label)
- first letter does not start at frame 0: 7 segments
- gaps between letters: 15; overlaps: 0; letters ending before they start: 0; zero-length letters: 12
- letters outside our vocabulary (digits, punctuation -> 'ignore'): 83
- frames with a usable label: 125899 of 127348 (98.9 %)
- loaded by `src/data/letter_labels.py` when `data.letter_labels: true` (default false; no loss uses them yet)

## 6. official_signer split seen through our CLUSTERING labels (for the record)

- train+val: {'S1': 531, 'S2': 263, 'S4': 7}
- test: {'S3': 494, 'S2': 2}
- our signers on both sides: ['S2']
- All splits now use the official ids, with which no split has a signer leak (checked by make_splits and train.py).
