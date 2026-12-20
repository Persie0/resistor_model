# Mobile resistor reader pilot

**The compact reader is worth testing on a phone. Keep the existing app model in place during that test.** The 418 KB real-only model read all bands in order on 80 of 124 real test crops. The 21.6 MB BandNet V2 reference read 70. This pilot used labeled crop geometry. It did not measure camera-to-result accuracy, and the difference is uncertain.

## What to open

The experiment ZIP contains the model repository at local commit `276052e`, training logs, evaluation JSON, PyTorch checkpoints, FP32 ONNX, LiteRT and output metadata. Start with `docs/column_reader.md` and the real-only example in `runs/real`. The two other runs are included for comparison. The separate synthetic ZIP has all 4,096 JPEGs, their PNG masks, a JSONL manifest and the audit. Extract it under `data/rendered` to skip generation.

For an already horizontal, tightly cropped resistor, run from the extracted `resistor_model` directory.

```bash
python -m pip install -e . ai-edge-litert
resistor-read-crop --model-dir runs/real horizontal_crop.png
```

The Flutter repository at `52d5f8c` expects detection boxes from model1225. These new assets consume rectified body crops and produce four tensors. They cannot directly replace that file. No app assets or remote branches were changed.

## Real-image results

An exact sequence requires every color and the band count in spatial order. The validation split selected the best EMA checkpoint within each run using the peak control. The table shows the gap-aware decoder for the new readers and the original ordered slots with count argmax for V2.

| Reader | Validation, 125 | Test, 124 | Test repeats, 48 | Test count, 124 | Top 1 / top 3 electrical, 86 |
|---|---:|---:|---:|---:|---:|
| Released V2, frozen | 78 | 70 (56.5%) | 31 | — | — |
| Compact, real images | 75 | 80 (64.5%) | 37 | 106 | 55 / 61 |
| Compact, extra real augmentation | 77 | 78 (62.9%) | 33 | 108 | 53 / 65 |
| Compact, real and rendered | 76 | 75 (60.5%) | 36 | 107 | 54 / 66 |

The real-only row had the highest observed test score. The extra-augmentation run led compact validation. The test-set ranking is exploratory. Comparing the real-only model with V2 yielded 23 additional correct reads and 13 lost reads. A paired 10,000-resample bootstrap gave a 95% interval of −1.6 to +17.7 percentage points for the observed 8.1-point gain. This interval only reflects the sampled groups. It does not account for different training sets, random seeds or model selection. Training overlap between released V2 and these photos is unknown.

**Synthetic images did not establish an accuracy gain.** Against equal training steps on real images, the mixed run gained 9 exact sequences and lost 12, a difference of −2.4 points with a 95% interval from −9.7 to +4.8. The mixed reader placed the correct electrical tuple in the top three on 66 examples versus 65 for that control and 61 for the shorter real-only run. These small differences do not demonstrate better generalization.

The electrical proxy uses the repository decoder on annotated colors. Only 86 of 124 test labels had a unique electrical interpretation. Another 29 were directionally ambiguous, and 9 were invalid under that decoder. The tuple includes resistance, tolerance and temperature coefficient where present. These are annotation-derived results without independent part specifications. The model's ranking shares are uncalibrated. For example, requiring share above 0.8 and retained mass of at least 0.2 gave 14 accepted reads and no errors for the real-only reader, covering just 16.3% of the 86 eligible cases. That sample cannot establish safety for automatic acceptance.

## What changed

- The reader keeps 128 horizontal columns. Four attention heads pool rows independently, then a short Transformer predicts band colors, centers, direction and count. The compact path costs about 18.95 million multiply-accumulates and has 88,889 parameters. The full proposal has 752,105 parameters and about 299.70 million multiply-accumulates, counting convolutions, linear projections and attention matrix products. The full proposal passed a one-epoch training and export smoke test only.
- Compared with the simple peak control, the gap decoder raised exact test reads from 77 to 80, 72 to 78, and 72 to 75 in table order. Transferring this decoder to V2's dense map and existence scores dropped V2 from 70 to 51. The original slot color scores are important. Shifting V2 crops ±0.5 source pixels changed predictions for 4 of 124 test crops.
- The generator ray-casts a parametric 3-D resistor and uses the same surface intersections for labels. The 4,096 training renders contain 425 three-band, 1,497 four-band, 1,372 five-band and 802 six-band codes. There are 868 parts with silver and 2,013 with adjacent equal colors. All 18,935 band boxes matched the mask bounds. The audit found no unreadable files, invalid boxes or duplicate JPEGs. The separate GLB shows a 10 kΩ, 1%, 50 ppm/K part.

## Scope and reproducibility

All compact runs used seed 42, AdamW, 48 epochs, batches of 24, EMA and cosine decay, with independently changing illumination and geometry. Each epoch had 580 real examples. The mixed run added 290 randomly sampled renders, and the matched control added 290 freshly augmented real examples. Each of those runs took 1,776 optimizer steps versus 1,200 for real-only. The matched control used one loader worker and the other runs used two. Training used PyTorch 2.8 CPU. The interval decoder used equal direction weights and no E-series bonus. Real training directions were unknown and masked.

The rres.v4 source is [Roboflow res-3kmcc / rres-evbwv v4](https://universe.roboflow.com/res-3kmcc/rres-evbwv/dataset/4), marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the scanner archive. The importer converted annotations, grouped likely capture families, reassigned partitions and rectified/augmented the photos. No source photos are included. There were 689 distinct accepted image hashes and 829 accepted instances. The 580/125/124 split has no crossing source IDs, session IDs or exact image hashes. Filename groups cannot guarantee distinct physical parts or phone families. All four real six-band parts landed in training, and no real silver bands were available. Performance on these categories is unknown.

The separate `resistor_images` revision `980a6d3` has 3,818 labels under `good_cropped`. Standard center-based YOLO interpretation places at least one box outside the frame in 3,726 files. Its YAML lists eleven names and declares ten classes. Those labels were excluded from the pilot pending verification of coordinate conventions and provenance. Research reference [Persie0/research, resistor-scanner-model](https://github.com/Persie0/research/tree/45456ac99d12/resistor-scanner-model) motivated the gap, glare, shift and coverage checks.

## Runtime and verification

| FP32 LiteRT reader | File bytes | Median / p95 invoke time |
|---|---:|---:|
| Compact | 417,872 | 0.62 / 0.74 ms |
| Full proposal, smoke weights | 3,123,440 | 7.93 / 8.34 ms |
| BandNet V2 | 21,604,716 | 220.57 / 291.30 ms |

These are single-thread XNNPACK measurements on one shared AMD EPYC cloud CPU with seeded input, five warmups and 60 timed calls. They exclude capture, alignment, copies and decoding. Phone timings and end-to-end accuracy remain unmeasured.

All three compact exports passed ONNX and LiteRT logit checks on 22 inputs. Across all 372 model–test crop comparisons, LiteRT reproduced PyTorch's spatial sequence, ambiguity flag and ordered electrical alternatives. The maximum absolute logit difference was under 0.000016. The full repository suite passed 201 tests including all 15 new tests. The same seven failures reproduced on the untouched base `931b9d6`, covering body recoloring, Colab dataset caching and recipe checks, legacy Mobile1D dimensions and PP-LiteSeg preview masks.

Use `summarize.py` for paired statistics after preparing the real data as described in the guide. The V2 baseline probe accepts `--split test --output runs/v2-test.npz` for `check_mobile.py`. Use `benchmark.py` with paths to TFLite models. The [frozen V2 release](https://github.com/Persie0/Playground/releases/tag/resistor-bandnet-v2-litert-20261016) is external. Its SHA-256 and per-split results are in the baseline JSON files.

The next useful experiment is a phone-held-out comparison with verified physical parts, including silver, six-band codes and repeated colors under glare. Compare wrong accepted readings at equal coverage before changing the scanner.
