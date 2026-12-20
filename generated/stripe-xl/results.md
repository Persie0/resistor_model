# Stripe XL experimental reader

**Keep [Horizontal XL](https://github.com/Persie0/resistor_model/releases/tag/horizontal-xl-v1) as the general baseline.** This 22.04 MB candidate helped on pre-aligned phone photos with weak labels and lost two exact reads on tight annotated bodies. The scanner app has not been changed.

## Where the misses came from

On 288 aligned validation photos, Horizontal XL perfectly matched 154 sequences. Of the 134 misses, 85 were single color errors, 27 had multiple color errors at the correct count, and 22 had a wrong count. Red, orange and gold were predicted as brown 17, 14 and 11 times respectively in equal-count sequences. Only one wrong sequence was an exact reversal. These comparisons concern spatial order. Electrical direction remains a separate ambiguity.

Forcing color sampling at the labeled centers increased exact reads from 154 to 169. On 93 tight validation crops it raised 63 to 72. This is a diagnostic using the same color logits and five-column votes. Weak label positions can be inaccurate. Both stripe localization and color discrimination need work.

## What changed

A local 71,020-parameter convolutional classifier compares the band to nearby paint using RGB, chromaticity and vertical brightness statistics. It sees the original crop and its horizontal reflection. The combined graph gives it 20% weight in the color logits, preserving the total stripe probability at each column. The base XL weights stay frozen. Both exports retain the same 64 × 256 RGB input and four outputs.

The generator now offers a phone palette and variable downsampling to simulate loss of detail. We measured median RGB in the middle 44 rows, four pixels around each labeled center, then took the median per color in each training set. For red the original 768 renders gave (178, 31, 30), the revised renders (145, 56, 56), and the aligned training photos (140, 54, 59). Across 11 colors with real references, the mean absolute difference of channel medians fell from 17.6 to 4.6 for phone photos and 16.5 to 6.9 for annotated bodies. This measures a fit to training data. Silver has no real reference.

Each specialist ran 36 epochs with the same seed. The 368 tight training bodies were sampled three times each alongside 2,372 aligned training photos per epoch. Render runs added 768 scenes per epoch using identical geometry seeds. The real-only control has fewer optimization steps. We averaged the final six checkpoints and compared the same 20% blend on validation.

| Additional images | Tight exact / 93 | Aligned exact / 288 |
|---|---:|---:|
| Original XL without a specialist | 63 | 154 |
| Specialist with real photos only | 64 | 157 |
| Specialist with original renders | 64 | 159 |
| Specialist with phone renders | 64 | 159 |

The revised palette better matches real stripe colors but provides no demonstrated exact-read gain over the original renders. The phone variant had 145 individual color mismatches on equal-count aligned validation examples versus 147 for the original renders. The candidate uses this variant. The training logs measure color at labeled centers, whereas the table evaluates the full decoder.

## Results on previously used test partitions

| Exact sequence | XL v1 | Stripe XL |
|---|---:|---:|
| Aligned phone photos, weak labels | 131/258 (50.8%) | 139/258 (53.9%) |
| Tight annotated bodies | 51/79 (64.6%) | 49/79 (62.0%) |
| Padded benchmark including the tight set | 79/124 | 78/124 |

On the aligned set, ten sequences improved and two regressed. The 95% paired bootstrap interval across 98 capture folders spans +0.8 to +5.2 percentage points. The weak target labels use horizontal band coordinates checked against the filename's resistance and tolerance. The same test partitions were used in earlier experiments. There is no independent camera or meter verification.

The candidate's first electrical suggestion agreed with 112/258 aligned labels versus 107/258 for XL. It included the expected tuple among its top three on 169 versus 167. Tied first choices count as unresolved. The default review filter suggested 60 values with 53 correct. The stricter filter requires top share above 0.9 and gave 25 correct out of 27 suggested values, covering just 10.5% of photos. On tight crops the candidate matched 37/58 uniquely decodable electrical labels at rank one and 46/58 in the top three. Keep alternatives visible and request another photo on uncertain scans.

The next useful data would be independently verified photos of the same physical resistors under different white balance, glare and focus conditions, with true first end and resistance. Prioritize brown, red, orange and metallic bands. Hold out entire devices and physical parts. Generating more of the same synthetic distribution has weaker evidence.

## Run and reproduce

Extract stripe-xl.zip and run from its root using Python 3.12. Supply a tightly cropped horizontal resistor, with both ends visible, in either orientation.

```bash
python -m pip install -e . ai-edge-litert
resistor-read-crop --model-dir runs/xl --strict horizontal_body.jpg
```

Omit --strict for the default review policy. This option changes when to recommend retaking the photo. The model still returns its candidate readings. The LiteRT and ONNX exports were checked against PyTorch on 22 inputs with maximum absolute errors below 0.000015. LiteRT matched PyTorch on all test colors and ranked tuples. Median single-thread cloud CPU time was 17.14 ms versus 16.27 ms for XL v1, excluding image preparation and decoding.

For training from the repository root, follow the [XL data preparation instructions](https://github.com/Persie0/resistor_model/blob/main/generated/horizontal-xl/results.md) for the rres.v4 split and the access-controlled aligned manifest. The model uses the previous XL checkpoint. Training used PyTorch 2.8 CPU with three OMP/MKL threads and one OpenBLAS thread. The two archives share random seeds with the earlier synthetic set. Keep them within training and in separate directories.

```bash
resistor-render --phone --count 768 --seed 731 --output data/phone
python -m resistor_model.train_stripe --rendered data/phone/manifest.jsonl --output runs/stripe/best.pt
python -m pip install -e '.[export,lite]'
resistor-export-columns --checkpoint runs/stripe/best.pt --output runs/stripe --lite
python -m resistor_model.tools.benchmark_horizontal --compact generated/horizontal-xl --xl runs/stripe --compare-stripe --photos data/extra/aligned.jsonl --split test
```

Use --specialist generated/stripe-xl/training/phone.pt to assemble weights without the training photos. The other specialist checkpoints are stripe.pt for real-only and rendered.pt for the original renderer. The separate phone-768.zip includes JPEGs, band ID masks and a train-only manifest. No source photos or private manifests are included. [rres.v4](https://universe.roboflow.com/res-3kmcc/rres-evbwv/dataset/4) and [resistor value training v8](https://universe.roboflow.com/resistorv1/resistor-value-training) are marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and were converted, cropped and augmented.
