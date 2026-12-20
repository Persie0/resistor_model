# Horizontal XL for a single resistor body

**Use the full, tightly cropped body after segmentation and rotation.** XL read every band in order on 51 of 79 tight test crops. The compact reader got 44 and BandNet V2 got 47. The 21.66 MB LiteRT file includes both orientations and a second framing. Each image needs just one call.

Download `horizontal-xl.zip` for the working Python package, decoder, models, training logs and evaluations. For mobile deployment, use `reader.tflite` with its matching `reader.json`. The release also includes `reader.onnx` and the combined PyTorch weights in `best.pt`. The [previous compact and 3D release](https://github.com/Persie0/resistor_model/releases/tag/column-reader-3d-v1) remains available.

## Try an image

Inside the extracted `horizontal-xl` directory, use Python 3.12 and run

```bash
python -m pip install -e . ai-edge-litert
resistor-read-crop --model-dir runs/xl --repeat 6 horizontal_body.jpg
```

From a repository checkout, use `--model-dir generated/horizontal-xl`. Keep both end caps visible. Use the segmentation mask to locate the body, rotate the original RGB image and trim the leads. Leave natural pixels around the curved edges. Either end can be on the left. Resize the entire crop directly to 256 pixels wide by 64 high with bilinear interpolation. No extra padding, horizontal flip, letterboxing or white balancing is needed.

Both exports accept float32 RGB in [0,1] with shape `[1,64,256,3]`. Read the output mapping and color order from `reader.json`. The four outputs are raw logits.

| Tensor | Shape | Use |
|---|---|---|
| seg | 1 × 128 × 14 | Outside, body and 12 colors from black through silver |
| ctr | 1 × 128 | Center of each band along the body |
| dir | 1 × 2 | Potential starting end, disabled in the default decoder |
| cnt | 1 × 4 | Band count from three through six |

The [Flutter scanner](https://github.com/Persie0/resistor_scanner) at `52d5f8c` uses a YOLO box interface. Run XL with a tensor interpreter after alignment and port the logic in `src/resistor_model/column_decode.py` for an app integration. The scanner and its model assets are unchanged.

## Held-out results

Exact means the **entire sequence**, including count, repeats and left-to-right order, matches the annotation. All three readers ran with FP32 LiteRT at native input sizes. V2 uses 768 × 128 with its original slot and count argmax decoder. Compact and XL both use the same gap-aware decoder at 256 × 64.

| Evaluation | Compact | BandNet V2 | XL | XL count correct |
|---|---:|---:|---:|---:|
| Tight annotated bodies | 44/79 (55.7%) | 47/79 (59.5%) | **51/79 (64.6%)** | 69/79 |
| Aligned photos with weak labels | 107/258 (41.5%) | 121/258 (46.9%) | **131/258 (50.8%)** | 227/258 |
| Previous padded benchmark | **80/124** | 70/124 | 79/124 | 110/124 |

The tight set uses only examples with body geometry, 77 boxes and two polygons. Neither colors nor band locations determine this crop. This tests idealized alignment, without measuring segmentation errors or a live camera pipeline. The padded set includes these 79 images and 45 instances that required band-based framing. The two sets overlap. XL recovered 13 tight reads that compact missed and lost six. The paired 95% bootstrap interval for the 8.9 percentage point difference spans −1.3 to +19.0 points. On adjacent repeats XL read 23/33 versus 21/33 for compact. These results have considerable uncertainty.

The separate aligned photos went straight through the resize step. They have noisy labels from capture folders held out of training. XL gained 29 and lost five versus compact. Resampling 98 test folders 10,000 times gave a paired interval of +4.9 to +13.9 points. Training overlap of [released V2](https://github.com/Persie0/Playground/releases/tag/resistor-bandnet-v2-litert-20261016) with these data is unknown. The previous benchmark was already used to compare older readers. Keep the three evaluations separate.

## Electrical readings and when to retake

The CLI returns ordered colors, centers, up to three candidate readings and a recommendation. A reversed code can be legally valid at a different resistance. For example, brown–black–red–brown can mean 1 kΩ or 12 Ω at 1%. Default decoding treats the ends equally. A weakly supervised direction head is available for further study.

- **review_value** means the spatial sequence has one valid electrical interpretation that matches the highest-ranked candidate. Ask the user to confirm it.
- **check_direction** means the stripe evidence is strong but either end can be read first. Display the alternatives.
- **retake** means to request a sharper view with less glare or more even lighting.

The review rule requires sequence support of at least 0.5, a top share above 0.8 and retained mass of at least 0.2. Sequence support multiplies the best layout weight by its selected color votes. These scores are uncalibrated. No E-series or direction prior is applied. The decision rule was fixed before test evaluation.

On tight crops, 58/79 annotations gave unique electrical targets. The remaining 12 were ambiguous and nine invalid under the color grammar. XL put the correct electrical tuple first on 37/58 and in the top three on 45/58. **Only 23 of all 79 crops received a value for review.** All 23 agreed with their annotations. The reader requested a direction check on five and a retake on 51. Validation had three errors in 25 suggested values. On the separate weak-label test, 52/60 suggested values agreed with the labels, covering 60/258 photos. The remaining 198 received a direction check or retake. These small, selected samples cannot establish reliability for automatic readings. Electrical targets come from annotations or filenames, without independent meter measurements. Neither test set establishes six-band or silver-band performance.

## Model and training

The 5,317,234-parameter network combines two separately fine-tuned readers. Each starts from a compact column encoder with four vertical attention heads. A local convolution tracks narrow stripes on all 128 columns. A second path groups eight adjacent columns into each of 16 tokens, then applies four 256-wide Transformer blocks and projects context back to the full stripe grid. Zero-initialized residual updates let the first training step reproduce the compact reader. An additional loss supervises color at each distinct annotated center.

Training varies crop extent, alignment, reflections, exposure, white balance, blur and flips. Both readers use all 580 rres training examples per epoch. Reader A adds 300 random examples per epoch from 1,267 extra COCO sources. Reader B adds 900 from 2,372 weakly labeled training photos. Neither run adds renders. The compact pilot found no consistent gain from the synthetic mix. Both checkpoints were selected at epoch 10 by validation results. The weighted selection criterion uses twice the exact peak-control count on tight crops plus the padded count, with half the aligned validation count added for B. Ties use repeated-color accuracy and then loss.

At inference, XL evaluates the original crop and a 232 × 56 version with replicated edges, each in both orientations. It undoes flips and padding on spatial predictions before averaging. Only reader B supplies the direction logits. XL read 63/93 tight validation crops versus 52/93 for compact, and 154/288 aligned validation photos versus 134/288. The bundled evaluation JSON includes confusion matrices, paired intervals, and coverage statistics. The `selection` section can use the recovered orientation on weak labels. The other tuple statistics always use uniquely decodable spatial codes.

## Runtime and verification

| FP32 reader | LiteRT bytes | Median / p95 invoke |
|---|---:|---:|
| Compact | 417,872 | 0.69 / 0.92 ms |
| Horizontal XL | 21,659,456 | 18.22 / 22.02 ms |

Five warmups and 60 timed invokes used one CPU thread on a cloud host. Phone latency, image preparation and decoding still need measurement. ONNX is 21,469,089 bytes. The exporter verified 22 inputs including ten real validation crops, their reversals, black and noise. Maximum absolute logit discrepancies from PyTorch were 0.0000083 for ONNX and 0.0000163 for LiteRT. LiteRT matched PyTorch's colors, review decisions and top-three electrical tuples throughout all three validation and test evaluations.

## Reproduce

See `docs/column_reader.md` to prepare rres.v4 and the two real-only compact initializers. The compact experiment ZIP also contains `runs/real` and `runs/repeat`. Use a fresh output directory for each training run. These commands assume that the repository is the working directory and both initializers are present under `runs`.

```bash
gh release download r1 -R Persie0/resistor_model -p 'resistor.value.training.v8i.coco.zip' -D data/extra
unzip -q data/extra/resistor.value.training.v8i.coco.zip -d data/extra/resistor.value.training.v8i.coco
resistor-import-coco --root data/extra/resistor.value.training.v8i.coco --output data/extra/v8.jsonl
resistor-import-body-crops --root ../resistor_images/good_cropped \
  --reference data/rres-v4/manifest.jsonl --output data/extra/aligned.jsonl

resistor-train-horizontal --init runs/real/best.pt --extra data/extra/v8.jsonl --output runs/xa
resistor-train-horizontal --init runs/repeat/best.pt --photos data/extra/aligned.jsonl \
  --extra-count 900 --seed 138 --batch-size 48 --epochs 15 --output runs/xb
resistor-train-horizontal --combine runs/xa/best.pt runs/xb/best.pt --output runs/xl/best.pt

# In the export environment
python -m pip install -e '.[export,lite]'
resistor-export-columns --checkpoint runs/xl/best.pt --output runs/xl --lite
python -m resistor_model.tools.benchmark_horizontal --split val --photos data/extra/aligned.jsonl
python -m resistor_model.tools.benchmark_horizontal --split test --photos data/extra/aligned.jsonl
```

Training used PyTorch 2.8 CPU. Set OMP and MKL threads to four for A or three for B and OpenBLAS threads to one. Seeds were 74 and 138. Conversion used PyTorch 2.11 CPU, litert-torch 0.11.1 and ai-edge-litert 2.4.1. Use `--crops` with local validation images to extend parity testing. The combined checkpoint contains both members under `first.*` and `second.*`.

## Data and attribution

- [rres.v4](https://universe.roboflow.com/res-3kmcc/rres-evbwv/dataset/4) and [resistor value training v8](https://universe.roboflow.com/resistorv1/resistor-value-training) are marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in their archives. Annotations were converted, cropped and augmented. The v8 filter removes shared source names, capture families and exact image hashes against rres and keeps one version per source.
- The additional `good_cropped` data requires access to `resistor_images` revision `980a6d3`. Its class count and vertical coordinates are inconsistent. The importer keeps plausible separated horizontal columns whose color sequence matches the filename's resistance and tolerance. It filters reference timestamps and exact duplicates. Out of 3,818 labels it kept 2,918 in 899 training, 111 validation and 98 test folders. Folder grouping cannot prove independence of physical components or cameras. The release includes weights and aggregate metrics only for these photos. No source images, source paths or private manifests are bundled.
- The [project research](https://github.com/Persie0/research/tree/main/resistor-scanner-model) motivated separate center and color supervision, alignment sensitivity checks and measuring errors alongside coverage.
