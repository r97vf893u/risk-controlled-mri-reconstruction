[![CI](https://github.com/r97vf893u/risk-controlled-mri-reconstruction/actions/workflows/ci.yml/badge.svg)](https://github.com/r97vf893u/risk-controlled-mri-reconstruction/actions/workflows/ci.yml) [![docker](https://github.com/r97vf893u/risk-controlled-mri-reconstruction/actions/workflows/docker-image.yml/badge.svg)](https://github.com/r97vf893u/risk-controlled-mri-reconstruction/actions/workflows/docker-image.yml)

# Risk-Controlled Certification for Accelerated Low-Field MRI Reconstruction

This project reconstructs low-field brain magnetic resonance imaging (MRI) scans from one quarter of the acquired data and screens every slice for quality. A statistical gate certifies slices or flags them for review, with a finite-sample guarantee on the average error of the certified set.

The fixed model and gate were tested on 25 new patients. The reconstructions were closer to an independent reference than the fully sampled scan, with a structural similarity of 0.759 against 0.640, and about as close as that scan after light smoothing (0.750). The error of certified slices stayed below the tolerance for every contrast, including scans with stronger undersampling or added noise. At two raised noise levels, the gate flagged 61 of the 62 slices that exceeded the tolerance, at the cost of flagging most of the acceptable ones.

![Zero-filled input, reconstruction, fully sampled scan, and target for the median slice of each contrast](artifacts/recon_panel.png)

## Data

M4Raw [1] contains 0.3 tesla brain scans from a four-channel coil in three contrasts, T1, T2, and fluid-attenuated inversion recovery (FLAIR). The training and validation subsets used here hold 158 studies with 155 distinct patient identifiers. T1 and T2 scans have three repetitions, and FLAIR scans have two. The scans come from healthy volunteers, called patients here after the identifier stored in the files.

The first repetition is the input, and the average of the remaining repetitions is the target. Keeping the input out of the target matters because shared noise would reward a model that just preserves it. However, learning from independently noisy targets follows Noise2Noise [2].

Only 195 of the 256 phase-encoding lines are acquired for T1 and T2, and 198 for FLAIR; the rest is zero padding. The undersampling mask is drawn from acquired lines, which makes the average acceleration a true $4\times$. The central 20 lines are always sampled.

| Split | Patients | Slices | Purpose |
| --- | --- | --- | --- |
| train | 78 | 4,266 | network weights |
| monitor | 16 | 864 | checkpoint choice, tolerances, noise limits, candidate thresholds |
| calibrate | 46 | 2,484 | gate fitting |
| eval | 15 | 918 | reported results |

All studies with a shared patient identifier stay in a single split. The project uses M4Raw version 1.1. Although version 1.5 corrected several patient identifiers, it has withdrawn studies 2022062708 and 2022062709 as duplicates; both are in the training split. The corrected identifiers place 17 patients in the eval split and leave every patient in a single split. The analysis keeps the original identifiers, which count two pairs of eval patients as one patient each.

A separate test subset from version 1.6 holds 25 further patients, with six repetitions for T1 and T2 and four for FLAIR. It was used once, after the model and the gate were final.

## Method

### Reconstruction

The network is an end-to-end variational network [3] with about 12.9 million parameters. It estimates coil sensitivity maps from the sampled center, then applies five refinement stages that combine a learned correction with consistency to the measured data. The training minimizes the $L_1$ error plus $0.5\,(1 - \mathrm{SSIM})$, where SSIM is the structural similarity index [4], for 30 epochs. Therefore, SSIM uses uniform $7 \times 7$ windows and the peak of the target slice as its data range. The masking scheme follows fastMRI [5]. Further, the evaluation uses the epoch with the lowest monitor loss.

Additionally, the warning score is the mean absolute difference between the final estimate and the measured k-space lines. It comes from the forward pass that produces the image.

### Gate

The error of a slice is $e = 1 - \mathrm{SSIM}$, limited to $[0, 1]$. The tolerance $\varepsilon$ for a contrast is the mean error of its fully sampled scans on the monitor patients. A certified set within tolerance is therefore at least as close to the reference, on average, as the full scan was on those patients.

The gate accepts a slice under two conditions. Its noise must not exceed the highest level found in the monitor patients for that contrast, and its warning score must not exceed a fitted threshold. The noise is the root mean square of the sampled k-space values in the eight outermost readout rows on either side, taken over all coils and divided by the peak of the zero-filled image.

So, slices from one patient are correlated, and the gate treats the patient as the sampling unit. For patient $i$ with $n_i$ slices, let $a_{ij}$ equal 1 when slice $j$ is accepted and 0 otherwise. The loss is

$$L_i = \varepsilon + \frac{1}{n_i} \sum_{j=1}^{n_i} a_{ij}\,(e_{ij} - \varepsilon).$$

Its expectation is at most $\varepsilon$ exactly when the risk of the accepted set is at most $\varepsilon$. Three candidate thresholds, the 0.5, 0.75, and 1.0 quantiles of the monitor scores, are tested together with the noise limit, using a betting p-value [6] and a Bonferroni correction. The gate keeps the largest threshold that passes, following Learn then Test [7]. When every candidate fails, all slices of that contrast are flagged.

For one contrast, the certified risk stays within tolerance with probability at least 90% over the draw of calibration patients, provided that new patients come from the population used for calibration. All three contrasts hold jointly with probability at least 70%. The guarantee concerns an average and does not cover individual slices.

## Results

These values come from the 15 eval patients unless stated otherwise. Brackets give approximate 95% intervals from resampling whole patients.

### Image quality

| Image | PSNR (dB) | SSIM | NMSE |
| --- | --- | --- | --- |
| zero-filled | 23.86 [23.72, 24.06] | 0.534 [0.525, 0.546] | 0.0818 [0.0796, 0.0838] |
| fully sampled | 27.98 [27.65, 28.33] | 0.614 [0.601, 0.631] | 0.0322 [0.0300, 0.0345] |
| smoothed full scan | 29.39 [29.15, 29.67] | 0.729 [0.718, 0.742] | 0.0231 [0.0220, 0.0242] |
| reconstructed, $4\times$ | 29.45 [29.17, 29.71] | 0.740 [0.729, 0.752] | 0.0233 [0.0221, 0.0247] |

PSNR is the peak signal-to-noise ratio, and NMSE is the normalized mean squared error. The smoothed scan applies a Gaussian blur of 0.8 pixels, a width chosen on training patients in the notebook. Most of the advantage over the raw full scan is noise removal. Compared to the smoothed scan, the reconstruction has a small advantage in SSIM and is nearly equal on the other two measures.

### Certification

| Contrast | Tolerance | Certified | Risk | Full scan | Difference from smoothed scan |
| --- | --- | --- | --- | --- | --- |
| T1 | 0.326 | 100.0% | 0.193 [0.179, 0.205] | 0.330 | -0.014 [-0.016, -0.012] |
| T2 | 0.365 | 98.4% | 0.235 [0.226, 0.244] | 0.379 | -0.014 [-0.015, -0.012] |
| FLAIR | 0.439 | 99.7% | 0.349 [0.329, 0.366] | 0.442 | -0.005 [-0.008, -0.002] |

The risk is the mean error of certified slices with patients weighted equally, and the last two columns use those slices as well. Image quality and certified shares are averages over slices.

### Warning score

The area under the risk-coverage curve (AURC) shows how well the score orders slices by error. The gain column places it between a random order (0%) and a perfect one (100%).

| Contrast | AURC | Gain | Slices above tolerance | AUROC |
| --- | --- | --- | --- | --- |
| T1 | 0.168 | 80% | 0 of 306 | not reported |
| T2 | 0.228 | 28% | 1 of 306 | not reported |
| FLAIR | 0.313 | 79% | 19 of 306 | 0.90 |

The area under the receiver operating characteristic curve (AUROC) is reported only when at least 10 slices lie on both sides of the tolerance. Both areas weight slices equally. The score orders T1 and FLAIR errors well and T2 errors weakly.

Across the three contrasts, 20 of 918 reconstructed slices exceed the tolerance, compared with 507 fully sampled slices. The tolerance is the mean error of a full scan, and a slice above it is not necessarily unusable. Most of the difference comes from noise removal.

### Tolerance sweep and resampling

![Certified share and realized risk across tolerances, with dotted lines at the tolerance of each contrast](artifacts/risk_escalation_frontier.png)

Over a grid from 0.05 to 0.60 in steps of 0.025, certification begins at 0.25 for T1, 0.30 for T2, and 0.40 for FLAIR, all below the tolerances in use. The realized risk stayed under the requested tolerance at every certified point. The gate chose its largest candidate threshold at all of these points, and the two stricter candidates were never selected.

![Certified-set risk across 200 patient-level resamples, with tolerances dashed](artifacts/risk_guarantee_resampling.png)

The calibration and eval patients were also pooled and divided again 200 times. Every contrast was certified in all resamples, with risk below tolerance throughout. The resamples overlap, which makes this a stability check and not independent evidence. The sweep and the resampling are descriptive and carry no guarantee.

### Harder scans

The fitted gate was applied unchanged to more strongly undersampled or noisier versions of the eval scans. These inputs differ from the calibration data, and the guarantee does not extend to them.

![Mean error and certified share under each input condition](artifacts/gate_stress.png)

The table gives the certified share, followed by the number of slices flagged among those above tolerance. The parentheses show how many of them the warning score flags without the noise limit, where the two counts differ.


| Input | T1 | T2 | FLAIR |
| --- | --- | --- | --- |
| $4\times$ | 100.0%, 0 of 0 | 98.4%, 0 of 1 | 99.7%, 1 of 19 |
| $6\times$ | 98.4%, 0 of 1 | 77.1%, 0 of 1 | 85.3%, 18 of 31 |
| $8\times$ | 85.9%, 4 of 4 | 43.1%, 5 of 7 | 65.4%, 41 of 52 |
| $4\times$, noise $\times 1.5$ | 60.5%, 1 of 1 (0) | 26.8%, 3 of 3 (0) | 49.0%, 38 of 38 (9) |
| $4\times$, noise $\times 2$ | 14.7%, 17 of 17 (1) | 0.0%, 24 of 24 (14) | 7.8%, 81 of 81 (37) |

The certified risk stayed below tolerance wherever slices were certified. The warning score responds to undersampling and largely misses noise, which the noise limit covers. With both conditions, the gate flagged all 164 failures at the two raised noise levels, compared with 61 for the warning score by itself.

The noise limit is strict. It also flagged most slices within tolerance at these levels, and it changed nothing under stronger undersampling, where 13 of 63 failures at $8\times$ still passed. The added noise is scaled from the measurement that the limit reads, which favors the gate in this test. Mean error never exceeded a tolerance, which leaves the behavior of the gate under an overall failure untested.

### New patients

The final test applied the unchanged model and gate to the 25 patients of the test subset, 450 slices per contrast. The main target uses the number of repetitions found in the training data, which keeps the tolerances applicable. A second target averages all remaining repetitions and contains less noise.

| Contrast | Tolerance | Certified | Risk | Slices above tolerance | Full scans above tolerance | Risk, cleaner target |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | 0.326 | 100.0% | 0.177 [0.166, 0.186] | 0 | 153 | 0.131 [0.120, 0.141] |
| T2 | 0.365 | 97.8% | 0.227 [0.221, 0.232] | 0 | 219 | 0.159 [0.152, 0.167] |
| FLAIR | 0.439 | 99.8% | 0.320 [0.307, 0.333] | 1 | 122 | 0.200 [0.190, 0.209] |

Against the main target, SSIM was 0.759 for the reconstruction, 0.640 for the full scan, and 0.750 for the smoothed scan, which was marginally ahead in PSNR and NMSE. Compared to the cleaner target, the values were 0.837, 0.653, and 0.817. The lower risk on that target shows that part of the measured error is noise in the reference.

The certified risk also stayed below tolerance under every harder condition. At the two raised noise levels, the gate flagged 61 of 62 slices above tolerance, compared with 24 for the warning score by itself, and it also flagged most acceptable slices. At $6\times$ and $8\times$ it flagged 29 of 35. The warning score ordered T1 and FLAIR errors well, with gains of 78% and 73%, while the gain for T2 was 5%, close to a random order.

## Limitations

- The tolerance is easy to meet because denoising by itself reduces the error of a full scan. Nearly every slice was certified at $4\times$, where the gate had little to separate and missed 19 of the 20 slices above tolerance.


- The reconstructions are visibly smoother than the target. SSIM does not show whether fine texture survives, and scans of healthy volunteers leave lesions untested. None of these results supports clinical use.


- The targets are noisy, most of all for FLAIR, whose target is a single repetition.


- The warning score is a weak guide to T2 errors, and the noise limit rejects many acceptable slices.


- The calibration uses 46 patients, the final test uses 25, and the tolerances rest on 16. All scans come from one dataset and field strength.


- The Gaussian blur is a basic denoiser. A stronger method applied to the full scan could outperform the reconstruction.


- The model, gate, and tolerances were fixed before the gate was applied to the eval patients. The smoothed comparison, the ranking gain, the AUROC rule, and the harder conditions were added after the first evaluation. The noise limit followed the first test on harder scans, which showed the missed failures. Its independent evidence is the test on new patients.

## Future work

A gate that limits the share of certified slices above tolerance would give a more direct promise than an average, although it would need more calibration patients. Joint reconstruction of the three contrasts could help FLAIR by drawing on shared anatomy.

## Running the project

Place the M4Raw training and validation `.h5` files anywhere under `data/`, then run the steps in order.

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q                          # unit tests
python data/data_processing.py     # device check
python src/train.py                # training, resumes from the last epoch
python evaluation/calibrate.py     # tolerances and gate
python evaluation/eval.py          # quality, risk, and image panel
python evaluation/sweep.py         # tolerance sweep and resampling
python evaluation/stress.py        # gate on harder scans
python evaluation/external.py ../M4Raw/multicoil_test   # final test on new patients
```

The last step takes the folder of the unzipped test subset, which must stay outside `data/`. The training took just under seven hours on an Apple M4 machine. Scans and trained weights are not included in the repository. Therefore, checkpoints record the patient of every scan and the split and mask settings, and later steps stop when any of these change. The notebook also needs Jupyter, which the requirements files leave out. A containerized version is described in [DOCKER.md](DOCKER.md).

The seeds fix the splits, masks, shuffling, and resampling. The code selects Apple silicon, CUDA, or CPU automatically, and small numerical differences between devices are expected.

## Repository layout

```
data/data_processing.py    transforms, masks, patient splits, and dataset
src/reconstructor.py       variational network and warning score
src/metrics.py             image quality, ranking, and patient-level intervals
src/gate.py                tolerances, noise limits, risk test, and thresholds
src/pipeline.py            shared settings, checkpoints, and saved gate
src/train.py               training
evaluation/calibrate.py    gate fitting
evaluation/eval.py         held-out report and image panel
evaluation/sweep.py        tolerance sweep and resampling
evaluation/stress.py       gate response to harder scans
evaluation/external.py     final test on new patients
tests/                     unit tests
EDA/EDA.ipynb              data exploration and choice of smoothing width
artifacts/                 figures and result tables
checkpoints/gate.json      fitted tolerances, noise limits, and thresholds
```

## License

The code is released under the [MIT License](LICENSE). The figures and the notebook contain images derived from M4Raw [1], which is distributed under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).

## References

1. Lyu et al. M4Raw: A multi-contrast, multi-repetition, multi-channel MRI k-space dataset for low-field MRI research. Scientific Data, 2023. [doi:10.1038/s41597-023-02181-4](https://doi.org/10.1038/s41597-023-02181-4)
2. Lehtinen et al. Noise2Noise: Learning image restoration without clean data. ICML, 2018. [arXiv:1803.04189](https://arxiv.org/abs/1803.04189)
3. Sriram et al. End-to-end variational networks for accelerated MRI reconstruction. MICCAI, 2020. [doi:10.1007/978-3-030-59713-9_7](https://doi.org/10.1007/978-3-030-59713-9_7)
4. Wang et al. Image quality assessment: From error visibility to structural similarity. IEEE Transactions on Image Processing, 2004. [doi:10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861)
5. Zbontar et al. fastMRI: An open dataset and benchmarks for accelerated MRI. 2018. [arXiv:1811.08839](https://arxiv.org/abs/1811.08839)
6. Waudby-Smith and Ramdas. Estimating means of bounded random variables by betting. Journal of the Royal Statistical Society Series B, 2024. [doi:10.1093/jrsssb/qkad009](https://doi.org/10.1093/jrsssb/qkad009)
7. Angelopoulos et al. Learn then test: Calibrating predictive algorithms to achieve risk control. 2021. [arXiv:2110.01052](https://arxiv.org/abs/2110.01052)
