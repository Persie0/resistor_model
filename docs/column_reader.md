# Reading color bands from a rectified resistor

The new reader takes one horizontal crop of the resistor body. It can sit after a body detector or segmenter and axis alignment. The linked Flutter scanner expects 2-D detections, so its current postprocessor cannot consume these tensors directly. The existing detector, BandNet variants and scanner assets are unchanged.

## Generate labeled 3-D examples

Install with Python 3.12 from the repository root. Rendering uses NumPy and OpenCV on the CPU. The mesh extra adds GLB export.

```bash
python -m pip install -e '.[dev,mesh,export]'
resistor-render --output data/rendered --count 4096 --seed 731
resistor-audit --manifest data/rendered/manifest.jsonl --image-root data/rendered
```

Use a new folder for each set and a different seed for independent batches. The following command generates a 10 kΩ, 1%, 50 ppm/K part and a GLB mesh with separate materials for each ring.

```bash
resistor-render --output data/example --count 1 --mesh --seed 10 \
  --colors brown,black,black,red,brown,red --body 68b9df \
  --angle -8 --exposure 0 --scale .90 --background board --damage 0
```

The renderer casts orthographic rays against a 3-D surface of revolution. The waist, shoulders, end caps, lead thickness, ring spacing and paint vary independently. Shading uses the surface normal, a directional light, highlights, metallic grain, cast shadows, scratches, chips and scorching. The GLB represents the clean part with straight leads. Bending, material wear, lighting and backgrounds are scene effects. The rendered scene is a simulation with approximate paint, optics and illumination. A damaged band can be hard to see even when its original color is known.

| Option | Meaning |
|---|---|
| `--colors` | 3–6 comma-separated colors in electrical order. Random sampling favors repeated digits, silver and six-band parts. |
| `--body`, `--radius` | Six-digit RGB hex and body diameter divided by length, from 0.20 to 0.45 |
| `--angle`, `--tilt`, `--scale` | In-plane degrees, out-of-plane degrees from −12 to 12, and frame coverage from 0.50 to 0.95 |
| `--background` | paper, board, wood or fabric |
| `--exposure`, `--damage` | −2 to +2 EV and wear intensity from 0 to 1 |

Every image has a JPEG, a lossless PNG ID mask and a JSONL row with the scene parameters. In the mask, 0 covers the background and leads, 1 is exposed body paint, and 2 through 7 identify the individual bands in electrical order. The IDs describe the underlying surface before wear and camera degradation. Body and band polygons are convex hulls of projected pixels. The loader transforms ring polygons before taking horizontal bounds so a diagonal band stays narrow. `first_band_index` identifies the electrical start in the original annotation list. Omit it for an unknown direction. The generator always sets `split` to `train`.

## Prepare and train

Extract the rres.v4 YOLO archive into `data/rres-v4`, with `data.yaml` at its root. Keep the synthetic directory separate. For new data, use verified physical IDs and sessions wherever possible. The importer approximates capture groups from filenames.

```bash
resistor-import-roboflow --root data/rres-v4 --output data/rres-v4/manifest.jsonl
resistor-split --manifest data/rres-v4/manifest.jsonl --output data/rres-v4/splits.json --group-session --seed 42

# CPU pilot with 580 real examples and 290 random renders per epoch
resistor-train-columns --root data/rres-v4 --synthetic data/rendered \
  --compact --epochs 48 --batch-size 24 --output runs/mix

# Real-only comparison with identical real-image exposure
resistor-train-columns --root data/rres-v4 --compact --epochs 48 \
  --batch-size 24 --output runs/real

# Real-only comparison with the same number of optimizer updates
resistor-train-columns --root data/rres-v4 --repeat-real --compact --epochs 48 \
  --batch-size 24 --workers 1 --output runs/repeat
```

The trainer samples extra images without replacement per epoch up to the pool size. `--render-ratio` defaults to 0.5 extra examples per real example. Only real validation examples select the best EMA checkpoint by exact sequence and then lowest loss. The trainer checks for overlapping IDs, image paths and sessions, rejects generated IDs in the real manifest and keeps the test partition out of model selection. Use a fresh output directory per run. Each run produces `settings.json`, `metrics.jsonl` and `best.pt`.

Omit `--compact` for the full asymmetric CNN, four-head vertical attention and three pre-norm Transformer layers from the [proposal](../TODO.md). The defaults are 180 epochs, batch size 256, AdamW at 0.002 with weight decay 0.05, cosine decay and EMA. On smaller devices reduce the batch size. Use `--mean-pool` to replace vertical attention with averaging, and `--consistency` for an extra KL loss across two relit views. The compact model averages eight rows at a time, then applies two small convolutions and two 64-dimensional encoder layers. Both models retain 128 columns. The attention heads can weight different rows independently under glare.

The data pipeline applies exposure and correlated white balance in linear RGB, saturation and gamma changes, shadows, glare, blur, resampling, JPEG, noise and geometric jitter. Targets follow flips. Dense cross-entropy uses 0.05 label smoothing and reduced background weights. The outer extent of an unannotated body and one column around band boundaries are ignored. CenterNet-style focal loss supervises Gaussian centers. Direction and count losses have weights 0.5 and 0.2. Unknown directions contribute no gradient.

## Evaluate and use the mobile model

```bash
resistor-evaluate-columns --root data/rres-v4 --checkpoint runs/mix/best.pt \
  --split val --output runs/mix/val.json
python -m pip install -e '.[export,lite]'
resistor-export-columns --checkpoint runs/mix/best.pt --output runs/mix --lite
resistor-read-crop --model-dir runs/mix --repeat 51 horizontal_crop.png
```

The exporter converts directly from PyTorch to FP32 ONNX and optionally to LiteRT. Tested conversion used PyTorch 2.11 CPU, litert-torch 0.11.1 and ai-edge-litert 2.4.1 in a separate environment. Pass `--crops path1.png path2.png` to include genuine crops and their horizontal reversals alongside seeded noise and a black image in parity checks. The command checks all four tensors against PyTorch and writes model hashes, shapes, LiteRT output positions and maximum absolute errors in `reader.json`.

Both exported models accept a float32 RGB tensor [1,64,256,3] with values in [0,1]. Rectify the source image once, allowing about 5% padding along the axis and 8% above and below. PyTorch training uses NCHW. The exported tensors contain logits.

| Name | Shape | Interpretation |
|---|---|---|
| seg | [1,128,14] | Outside, body, then black, brown, red, orange, yellow, green, blue, violet, gray, white, gold and silver |
| ctr | [1,128] | One center score per column |
| dir | [1,2] | Electrical start on left or right |
| cnt | [1,4] | Three, four, five or six bands |

The spatial control uses the count head and strongest peaks. The alternative decoder looks for visible gaps between equal-color peaks and can recover an isolated stripe with a weak center. It scores up to six layouts and three colors per position, checks both electrical directions, merges equal resistance/tolerance/tempco tuples, and returns up to three distinct alternatives. The optional E-series bonus favors common values softly. `--direction-weight` defaults to zero because real labels lack verified orientation. The single-black-band special case requires explicit `allow_zero=True` in Python and has no real training examples.

**Treat ranked alternatives as suggestions.** The share is relative to enumerated legal candidates. Retained mass tracks the probability kept before the E-series bonus. Neither measures the probability that a scan is correct. Keep alternatives visible or ask for another photo when direction or evidence is uncertain. Use validation to set any acceptance threshold before testing. The evaluation JSON includes exact spatial counts, repeated-color results, a confusion matrix (rows are truth), top-1 and top-3 tuple counts on uniquely decodable annotations, and wrong-read rates versus coverage. Only verified electrical labels can establish true nominal-value accuracy.

## Reproduce the frozen baseline probe

```bash
python -m resistor_model.tools.probe_v2 --root data/rres-v4 \
  --model /path/to/resistor_bandnet.tflite --output runs/v2.npz
```

The probe caches outputs from the [released V2 model](https://github.com/Persie0/Playground/releases/tag/resistor-bandnet-v2-litert-20261016) on the real validation partition at 0 and ±0.5 source pixels along the long axis. It also compares the slot result against an experimental decoder using slot existence scores as peaks on a resampled V2 dense map. The latter discards the original slot color scores. Keep the original decoder for V2.

The experiments follow the [project research](https://github.com/Persie0/research/tree/main/resistor-scanner-model), including [CenterNet](https://arxiv.org/abs/1904.07850) for separated centers, [sampling sensitivity](https://proceedings.mlr.press/v97/zhang19a.html) for the shift check, [resistor-specific glare research](https://www.jstage.jst.go.jp/article/ieejeiss/136/11/136_1532/_article/-char/en) for surface reflections and [selective classification](https://arxiv.org/abs/1705.08500) for error versus coverage.
