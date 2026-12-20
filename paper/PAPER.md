# Spiking Keyword Spotting on SHD under Speaker-Disjoint Selection: Re-tuned Baselines, a Cochlea-Derived Place-Tied Delay Layer, and an Integer Path to a 5k-LUT FPGA

Yagnesh Kumar Koduru, Independent Researcher. December 2026.

Markdown rendering of `paper/main.tex` (same text, tables and numbers; the
PDF is `paper/main.pdf`). Citations are given as author-year; full entries
are in `paper/refs.bib` and `paper/sgfa_refs.bib`.

## Abstract

Many strong results on the Spiking Heidelberg Digits (SHD) benchmark select
models on the test set, because the dataset has no validation split; results
with held-out validation cluster at 93.2-93.8%. We study spiking keyword
spotting on SHD with whole training speakers held out for validation, every
choice made on validation, and one test read per final model. Delay-network
recipes assembled from published components (learnable synaptic delays,
spiking neurons, speaker-variation and test-time augmentation) reach pool
means of 94.31 to 95.56% over 6-7 seeds, a distilled model 95.63 +/- 0.18%
and a validation-chosen five-member committee 96.02%. This is a re-tuned
baseline, and the pre-specified rule picked the weakest delay-network recipe:
validation and test ranks correlate at only 0.19. Our contribution is a first
layer whose synaptic weights and delays depend only on the offset in cochlear
place, motivated by a derivation from the SHD cochlea model that a
vocal-tract length change translates the input along place. In a
pre-registered six-seed ablation it matches the dense layer (-0.11 +/- 1.05
points) with 373 times fewer first-layer synaptic parameters, but the
derivation's prediction that channel warping is redundant is refuted
(removing it costs 2.08 +/- 0.65 points). We also report a 37.4k-parameter
bit-exact integer model (91.34 +/- 1.80%), an event-driven core that fits an
iCE40UP5K FPGA and matches its integer reference on all 2,264 test inputs,
and, in an appendix, an exact gate between event-driven and delta execution
of spiking attention, which saves 1.21-1.37 times the operations of the
better fixed policy on SHD but only 1.01-1.08 times on released
event-camera convolutional networks.

## 1 Introduction

The Spiking Heidelberg Digits dataset (Cramer et al. 2022) is the most widely
used benchmark for temporal processing in spiking neural networks (SNNs). It
has a training file of 8,156 spoken digits from 10 speakers and a test file
of 2,264 digits in which 81% of the samples come from two speakers who never
occur in training. Because no validation split is provided, several of the
best published accuracies (95-96.4%) select models or epochs on the test
file, which their authors state openly (Hammouamri et al. 2024; Baronig et
al. 2025; Schoene et al. 2024; Wang et al. 2026). Results that hold out part
of the training file for validation are 1.5-3 points lower: 93.79 +/- 0.76%
for SE-adLIF with a random 20% split (Baronig et al. 2025), 93.73 +/- 0.69%
for DelRec (Queant et al. 2025), 93.5 +/- 0.7% for EventProp with
leave-one-speaker-out cross-validation (Nowotny et al. 2025) and 93.24 +/-
1.0% for event-based delay learning (Meszaros et al. 2025). A random split
shares speakers with training, so it measures a different generalisation gap
from the one the test file measures.

This paper asks two questions under a protocol that reproduces the test
condition: validation on whole held-out training speakers, selection only on
validation, one test read per final model. First, how far do published
components go when tuned this way? Second, does a first layer built from the
physics of the SHD front end help? We answer the first with a re-tuned
baseline that we do not claim as a method, and the second with a
pre-registered ablation whose outcome is mixed. We also take the smallest
useful model down to integer arithmetic and an FPGA datapath, because the
motivation for SNNs on this task is low-power hardware.

**Contributions.**

1. **Measurements under speaker-disjoint selection.** With validation on
   training speakers 6 and 7 and one test read per model, delay-network
   recipes built from re-tuned published components give pool means of
   94.31-95.56%, a distilled student 95.63 +/- 0.18% and a validation-chosen
   five-member committee 96.02% (Section 5). We report every pool, including
   the fact that the pre-written selection rule chose the weakest of the
   three delay-network recipes, and we quantify why: validation accuracy on
   two held-out speakers ranks 24 models with a Spearman correlation of 0.19
   to their test accuracy.
2. **Place-tied delay synapses.** From the basilar-membrane model used to
   generate SHD we derive that a uniform vocal-tract-length change translates
   the spike raster along cochlear place. We build a first layer whose weights
   and delays depend only on place offset and test it with three comparisons
   fixed before launch (Section 6). It matches the dense layer in accuracy at
   373 times fewer first-layer synaptic parameters and a 10.7 times smaller
   fan-out per input event. The derivation's second prediction, that linear
   warping of the channel axis is redundant, is refuted; the place-tied layer
   reduces, but does not remove, the dependence on that augmentation.
3. **An integer path.** A 37,396-parameter adaptive network trained with
   quantisation and selected by speaker-fold cross-validation reaches 91.34
   +/- 1.80% as a bit-exact integer model; an event-driven inference core for
   a network of that size fits 84% of the logic of an iCE40UP5K FPGA at
   22 MHz and matches its integer reference on all 2,264 test inputs after a
   fix that this conformance test exposed (Section 7). The trained model and
   the core do not yet implement the same neuron; we state the gap.

Appendix B adds a separate, incremental result on executing a trained
spiking-attention network exactly with fewer operations; the saving is task-dependent and largely vanishes on released
event-camera networks.

## 2 Related work

**SNNs on SHD.** Surrogate-gradient training (Neftci et al. 2019) of
recurrent adaptive neurons (Yin et al. 2021; Bittar and Garner 2022; Baronig
et al. 2025) and learnable synaptic delays (Hammouamri et al. 2024; Deckers
et al. 2024; Queant et al. 2025; Meszaros et al. 2025) are the main
architectural ingredients of strong SHD models. DCLS delays
(Khalfaoui-Hassani et al. 2023; Hammouamri et al. 2024) learn one real-valued
delay per synapse through a Gaussian kernel whose width is annealed; our
delay synapses re-implement this idea. Speaker-variation augmentation
(channel shift and same-class blending) is what the cross-validated EventProp
result relies on (Nowotny et al. 2025). Published protocols differ, and we
quote each number with its protocol (Table 1).

**Vocal-tract length and frequency-axis invariance.** Under a uniform scaling
model, a change of vocal-tract length scales formant frequencies and becomes a
translation on a logarithmic frequency axis; this motivated the scale
transform (Umesh et al. 1999), warping-invariant features (Mertins and
Rademacher 2006), scattering along log-frequency (Anden and Mallat 2014) and,
as augmentation, vocal tract length perturbation (Jaitly and Hinton 2013).
Convolution along the frequency axis in speech CNNs was motivated by exactly
these shifts (Abdel-Hamid et al. 2014). In SNNs, a recent model replaces
dense recurrent weights by a shared kernel along the channel index together
with learnable recurrent delays, motivated by correlations between
neighbouring channels and without an equivariance argument (Zebendo et al.
2026). We found no prior work that derives the translation from the cochlea
model used to generate SHD, or that ties learnable spiking delays across
cochlear place in the input layer.

**Ensembles and distillation.** Greedy ensemble selection (Caruana et al.
2004), temperature scaling (Guo et al. 2017), ensembles of SNNs (Neculae et
al. 2020) and knowledge distillation (Hinton et al. 2015) are used here as
published.

**Low-power hardware.** ReckOn (Frenkel and Indiveri 2022) and Xylo Audio
(Bos and Muir 2024) are spiking recurrent processors with integer neuron
state; bit-shift quantisation-aware training of integer LIF updates appears
in recent work on Xylo (Addy et al. 2026), and training through wrap-around
arithmetic was studied for conventional networks (Ni et al. 2021). Our
integer model and core are engineering in this tradition, not a new method.

**Table 1.** Published SHD reference points with the protocol under which
each was obtained ("test-selected": the test set served as validation for
epoch or model choice). Numbers as printed in the cited papers.

| Method | Test acc. (%) | Params | Protocol |
|---|---|---|---|
| SpikCommander (Wang et al. 2026) | 95.88 +/- 0.39 (5 seeds) | 0.19 M | no validation split |
| Event-SSM (Schoene et al. 2024) | 95.9 | 0.4 M | test-selected |
| SE-adLIF (Baronig et al. 2025) | 95.81 +/- 0.56 | 0.45 M | test-selected |
| DCLS delays (Hammouamri et al. 2024) | 95.07 (95% CI +/-0.24) | 0.2 M | test used as validation |
| SE-adLIF, SHD* (Baronig et al. 2025) | 93.79 +/- 0.76 | 0.45 M | random 20% of train held out |
| DelRec (Queant et al. 2025) | 93.73 +/- 0.69 | 0.24 M | 20% of train held out (v2) |
| EventProp (Nowotny et al. 2025) | 93.5 +/- 0.7 (n = 8) | - | leave-one-speaker-out CV |
| Event delays (Meszaros et al. 2025) | 93.24 +/- 1.0 | - | leave-one-speaker-out CV |
| SE-adLIF 1 layer, SHD* (Baronig et al. 2025) | 93.18 +/- 0.74 | 37.5 k | random 20% of train held out |

## 3 Method

### 3.1 Input and network

Spikes of the 700 cochlear channels are binned at 10 ms over 1 s (T = 100)
and summed over groups of five adjacent channels, giving C = 140 input
channels with small integer counts. A synapse from input channel c to unit j
has a weight w_jc and a real delay p_jc in [0, D-1] steps, D = 25 (up to
240 ms). During training the delay acts through a normalised Gaussian kernel
over the D taps,

    I_j[t] = sum_c w_jc sum_{d=0}^{D-1} g_sigma(d - p_jc) x_c[t - d],   g_sigma(u) ~ exp(-u^2 / 2 sigma^2),   (1)

with sigma annealed from D/2 to 0.5 over the first half of training, as in
DCLS (Hammouamri et al. 2024). Two hidden layers of 512 LIF neurons with batch
normalisation and dropout 0.4 feed a readout of 20 leaky integrators through
delayed synapses; the loss is cross-entropy on the time-summed per-step
softmax (Bittar and Garner 2022). Variants use adaptive LIF neurons with
symplectic-Euler updates (Baronig et al. 2025) (256 per layer) or a one-block
spiking self-attention network (the SG-FA backbone of Appendix B).

### 3.2 Augmentation and test-time augmentation

Training batches are augmented with a random channel shift of up to +/-8
pooled channels (40 raw channels), same-class blending (Nowotny et al. 2025),
a linear warp of the channel axis by a factor in [0.9, 1.1] around a random
anchor (a vocal-tract-length perturbation analogue, Jaitly and Hinton 2013),
time stretch +/-10%, time shift +/-5 bins and 2% bin dropout; one recipe adds
mixup (Zhang et al. 2018). At test time the class scores of five
deterministic views are averaged: identity, time stretch by 0.92 and 1.08,
and channel shift by +/-1 ("warpshift5"); this policy and the soft delay form
were fixed on validation before any test read.

### 3.3 Place-tied delay synapses (ours)

**Derivation.** SHD was generated with a hydrodynamic model of the basilar
membrane (Cramer et al. 2022) that follows Sieroka et al. (2006): stiffness
S(x) = C0 exp(-alpha x) - a and constant effective mass m, with C0 = 1e9
g s^-2 cm^-2, alpha = 3.0 cm^-1, m = 0.05 g cm^-2 and a = 35 (printed with
unit kg s^-2 cm^-2), evaluated at 700 equally spaced places on (0, 3.5 cm].
The local resonance condition m w^2 = S(x) gives the place of best frequency

    x(w) = -(1/alpha) ln((m w^2 + a) / C0).   (2)

Under the uniform scaling model of vocal-tract length, a speaker change
multiplies formant frequencies by lambda, and

    x(lambda w) - x(w) = -(2/alpha) ln(lambda) + eps(w),   |eps(w)| <= a / (alpha m w^2).   (3)

With a read in g units as 3.5e4 (the kg unit taken literally), eps is
0.024 cm at 500 Hz and 0.006 cm at 1 kHz, about one raw channel; read as 35
in g units it is negligible above 100 Hz. In both readings, a uniform
vocal-tract-length change acts on this front end as a translation along place
by (2/alpha) ln(lambda), the same at all but the lowest frequencies: a 10%
change moves the raster by 0.064 cm, about 13 raw or 2.5 pooled channels. Two
predictions follow: (i) a translation-equivariant first layer represents
speakers of different vocal-tract length with shifted copies of the same
features; (ii) a linear stretch of the channel axis, as in our warp
augmentation, does not correspond to any uniform vocal-tract change on this
front end and should be redundant next to channel shift.

**Layer.** The place-tied layer has F filters, each spanning K adjacent input
channels, applied with stride s along place. Filter f at place q receives

    I_{f,q}[t] = sum_{k=0}^{K-1} w_fk sum_{d=0}^{D-1} g_sigma(d - p_fk) x_{q s + k - floor(K/2)}[t - d],   (4)

so weight and delay depend only on the offset k, and batch normalisation
statistics are shared per filter. The layer commutes with translations of the
input by multiples of s channels, up to the array ends. We fixed F = 16,
K = 12, s = 4 by hand before any run, which gives F ceil(C/s) = 560
first-layer units. The first-layer synaptic parameters drop from
2 x 140 x 512 = 143,360 (weights and delays) to 2 x 16 x 12 = 384, a factor
of 373, and each input event reaches F K / s = 48 units instead of 512. The
rest of the network is the dense LIF 512 recipe, so the second layer grows
from 512 x 512 to 560 x 512 synapses and the whole model shrinks by 13.7%
(690,176 to 595,360 parameters).

### 3.4 Committees and distillation

Committees average member class probabilities, optionally after per-member
temperature scaling fitted on validation negative log-likelihood (Guo et al.
2017). Members are added greedily by validation accuracy (Caruana et al.
2004), and the combination rule per committee size is the one with the higher
validation accuracy. Distilled students are trained with an added KL term
(weight 0.5) toward a committee of teachers evaluated on the same augmented
batch (Hinton et al. 2015).

## 4 Experimental setup

**Data.** SHD (Cramer et al. 2022), official train and test files
(https://zenkelab.org/datasets/); SHA-256 of the test file 47d8621a...5df3.

**Protocol.** Validation uses training speakers 6 and 7 (1,217 samples,
14.9%), chosen by a fixed rule (the subset of at most two speakers whose share
is closest to 15%) before any run. Screening runs never evaluate the test
file. In "split" runs the checkpoint is the best validation accuracy over raw
and exponential-moving-average weights in the second half of training. "Full"
runs train on the whole training file with schedule and weight choice (final
epoch, EMA) fixed in advance from split runs, as in the EventProp protocol
(Nowotny et al. 2025). Every final run reads the test file once and records
the reading in its result file. The small integer model uses five speaker
folds (two training speakers each) for cross-validation and deploys the EMA
weights at the cross-validated epoch (Section 7).

**What was fixed before testing, and what was not.** Before any test read we
committed the protocol, the three split recipes, the full-train variant, the
test-time augmentation policy, the distillation weight and temperature, and,
for the ablation, the layer hyperparameters, arms and decision rule. We did
not designate one split recipe as the headline in advance; the written rule
(highest validation mean) selects the mixup recipe. The study also followed
an earlier phase of this project (September to November 2026) whose recipes
were developed while reading the test file; those results are excluded from
this paper (Appendix A), but the experience gained there is not undone.
Readers should treat the test file as lightly used rather than pristine.

**Training.** AdamW with learning rate 2e-3 (delays 5e-2, neuron parameters
1e-2), 5-epoch warm-up and cosine decay to 1%, batch 256, gradient clipping
1.0, EMA decay 0.999, 150 epochs (300 for mixup recipes). Seeds 11-16 for
split pools and ablations, 31-37 for full-train, 21-23 and 41-43 for
distilled students.

**Hardware and cost.** NVIDIA L4 GPUs (AWS g6.xlarge), three jobs per GPU,
22-30 s per epoch for the 690k-parameter model. All 37 cloud runs of this
study (pilots, screens, finals, ablations, small model) took 41.3
instance-hours, about USD 33 at the recorded spot and on-demand prices
(estimate from the run ledger).

## 5 Results

Figure 1 (`figures/fig_pools.pdf`): test accuracy of every final model with
pool mean and standard deviation; the orange pool is the one chosen by the
pre-written validation rule; dashed lines mark the best published results
with held-out validation.

**Table 2.** Single models under the speaker-disjoint protocol (test read
once per model). Mean +/- sample SD over seeds; validation is the mean
accuracy on speakers 6 and 7 with test-time augmentation.

| Pool | Recipe | Params | Seeds | Test (%) | Best seed | Val. (%) |
|---|---|---:|---:|---|---:|---:|
| f_r1 | LIF 512x2, 150 ep | 690,176 | 6 | 95.55 +/- 0.54 | 95.94 | 84.90 |
| f_r2 | f_r1 + mixup, 300 ep (rule-chosen) | 690,176 | 6 | 94.31 +/- 0.36 | 94.96 | 85.72 |
| f_r3 | adLIF 256x2 + mixup, 300 ep | 216,064 | 6 | 94.80 +/- 0.72 | 95.36 | 85.24 |
| f_ssa | spiking self-attention, no TTA | 155,028 | 6 | 92.75 +/- 0.31 | 93.24 | 84.41 |
| f_kd | f_r1 + distillation from a 3-committee | 690,176 | 3 | 95.63 +/- 0.18 | 95.80 | 85.81 |
| f_full | f_r1 on all speakers, final EMA | 690,176 | 7 | 95.56 +/- 0.25 | 95.94 | - |
| f_kdfull | f_full + distillation | 690,176 | 3 | 95.82 +/- 0.23 | 96.07 | - |

**Single models.** The plain LIF recipe with delays and augmentation reaches
95.55 +/- 0.54% in split mode and 95.56 +/- 0.25% when trained on all
speakers. These numbers exceed the published held-out-validation results of
Table 1 by about 1.8 points under a stricter validation split, but they are
not the headline the protocol selects: the pre-written rule chooses the mixup
recipe, whose test mean is 94.31 +/- 0.36%. The distilled student f_kd, whose
recipe was fixed before its test read and whose teachers were chosen on
validation, is the cleanest single-model number at 95.63 +/- 0.18% (3 seeds).
On validation, augmentation is the largest lever: a 256x2 adaptive model
rises from 79.2% without augmentation to 84.4% with it (screening, two seeds).
Every component of these recipes is published; we call them re-tuned
baselines.

**Validation does not rank models.** Over the 24 split-mode models,
validation and test accuracy have a Spearman rank correlation of 0.19
(Pearson 0.25; Figure A1). The single best validation model scores 94.30% on
test. Two held-out speakers are too few to resolve differences of about one
point; the small-model study therefore switched to five-fold speaker
cross-validation.

**Table 3.** Committees of the 24 split-mode models; members, temperatures and
the combination rule chosen on validation only. Full-train committees have no
validation and use the first N seeds.

| Size | Rule | Test (%) | Val. (%) | Test, mean over subsets (%) | Full-train, first N (%) |
|---:|---|---:|---:|---|---:|
| 3 | temperature | 95.85 | 88.74 | 95.41 +/- 0.70 (2,024) | 95.94 |
| 5 | temperature | 96.02 | 88.66 | - | 95.89 |
| 7 | temperature | 95.76 | 88.66 | - | 95.89 |

**Committees.** The validation-chosen committees reach 95.85, 96.02 and
95.76% for 3, 5 and 7 members. Plain probability averaging gives 93.60% at
seven members, because the self-attention members produce sharp outputs
(maximum probability about 0.8) while the delay networks' time-averaged
softmax is nearly flat (0.11-0.21) and the sharp members dominate the
average; temperature scaling fitted on validation removes this. Distillation
transfers most of a committee into one model: f_kd reaches 95.63% against its
teacher committee's 95.85%.

**Against the target.** The project set 96.5% for single models and
committees. It is not met: the best clean single-model pool is 95.63 +/-
0.18% (split) or 95.82 +/- 0.23% (full-train), the best committee 96.02%.

## 6 Ablation of the place-tied layer

**Table 4.** Pre-registered ablation (seeds 11-16, split protocol, test read
once per seed). Paired differences are per-seed test differences; p is the
exact two-sided sign-flip test over 6 pairs (smallest attainable 0.031).

| Arm | Params | Test (%) | Val. (%) |
|---|---:|---|---:|
| Dense layer 1, warp on (f_r1) | 690,176 | 95.55 +/- 0.54 | 84.90 |
| Place-tied layer 1, warp on | 595,360 | 95.44 +/- 0.88 | 85.72 |
| Dense layer 1, warp off | 690,176 | 93.47 +/- 0.68 | 82.07 |
| Place-tied layer 1, warp off | 595,360 | 94.30 +/- 0.41 | 84.81 |

| Comparison | Paired test diff. | p |
|---|---|---:|
| Place-tied - dense (warp on), pre-stated | -0.11 +/- 1.05 | 1.00 |
| Warp off - on (place-tied), pre-stated | -1.14 +/- 0.81 | 0.063 |
| Warp off - on (dense), pre-stated | -2.08 +/- 0.65 | 0.031 |
| Place-tied - dense (warp off), exploratory | +0.83 +/- 0.75 | 0.063 |

The three comparisons and the decision rule were written down before launch:
the place-tied layer is credited with a gain only if its six-seed test mean
exceeds the dense reference by more than the standard deviation of the paired
differences. Figure 2 (`figures/fig_ablation.pdf`) shows per-seed values.

**Accuracy.** The place-tied layer does not improve accuracy (-0.11 +/- 1.05
points, p = 1.0); by the pre-stated rule there is no gain. It is also not
worse beyond seed noise, and one seed (12) accounts for the deficit. Its
validation mean is 0.8 points higher.

**Memory and fan-out.** At equal accuracy the first layer stores 384 instead
of 143,360 synaptic parameters and each input event updates 48 instead of 512
units. Training cost per epoch is similar (23.3 against 22.3 s on one L4,
three jobs per GPU).

**The warp prediction fails.** Prediction (ii) of Section 3.3 says the linear
channel warp should be redundant. Removing it costs 2.08 +/- 0.65 points for
the dense model and 1.14 +/- 0.81 for the place-tied model, so the prediction
is refuted for both. The equivariant layer absorbs part of the warp's effect:
without warp it is 0.83 points better than the dense layer (an exploratory
comparison, p = 0.063). We read this as follows. The derivation is exact only
for uniform formant scaling, while real speaker differences are not uniform
across formants, and the channel-shift augmentation already supplies uniform
translations of up to 40 raw channels. A warp around a random anchor produces
place-dependent shifts, which neither the shift augmentation nor a
translation-equivariant layer covers. In addition, our layer is equivariant
only to shifts by multiples of the stride (4 pooled channels, 0.1 cm), while
a 10% vocal-tract change moves the raster by about 2.5 pooled channels.

## 7 Integer model and FPGA datapath

**Integer model.** The small model is one recurrent layer of 128 adaptive
neurons on the 140 pooled inputs, without delays (37,396 parameters, 8-bit
weights). Its state update is integer:

    v' = wrap16(v - (v >> k_v) + i - u),   z = [v' >= 64],   v <- v' (1 - z),
    u  <- wrap16(u - (u >> k_u) + ((a v) >> 8) + b z),

with per-neuron shifts k_v, k_u and integers a, b learned through a
continuous relaxation and straight-through rounding during
quantisation-aware training; the readout is the argmax of summed leaky
integer accumulators. This is an integer, bit-shift form of adaptive LIF
(Bittar and Garner 2022; Baronig et al. 2025); learnable shift leaks under
quantisation are published (Addy et al. 2026), so we claim no method here.
Selection used five speaker folds: every configuration was trained once per
fold without test reads, and the configuration and epoch E* with the best
fold-averaged EMA validation curve were deployed.

**Table 5.** Small model, final runs (one test read per seed). Seed s holds
out speaker fold s-1 during training. The deployed model is integer; the
PyTorch integer mode and an independent NumPy integer path agree on every test
sample.

| | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean +/- SD |
|---|---:|---:|---:|---:|---:|---|
| Held-out speakers | 2, 6 | 3, 11 | 0, 7 | 1, 10 | 8, 9 | |
| Test, integer-exact (%) | 92.45 | 88.16 | 91.87 | 91.83 | 92.40 | 91.34 +/- 1.80 |
| Hidden spikes per neuron and step | 0.400 | 0.381 | 0.398 | 0.403 | 0.400 | |

The result, 91.34 +/- 1.80%, is 1.8 points below the one-layer SE-adLIF model
of the same size (93.18 +/- 0.74%, random 20% validation split, Baronig et al.
2025). The seed that holds out the hardest fold (speakers 3 and 11) is the
outlier. On the five-fold validation the borrowed softmax-sum readout loss
recovers the 2.3 points that quantisation costs; a rate penalty cuts hidden
spikes 2.7 times for 0.2 points; an 18-bit state does not help, so the 16-bit
wrap-around (75k-186k wraps over the test set) does not limit accuracy. A
later screen chose a 2x96 model (43,796 parameters) by the same rule, but its
final runs were not made, so it has no test result.

**Event-driven core.** The core processes input events, recurrent spikes of
the previous step and readout updates in a time-multiplexed datapath with
P = 8 lanes, 8-bit weights, 16-bit saturating membranes with leak
v - (v >> 3) and subtractive reset, and a list of the words of hidden neurons
that fired, so recurrent and readout work scale with the number of spikes. On
an iCE40UP5K (Lattice 2025) the 37,376 weights of a 140-128-20 network sit in
the four 256-kbit single-port RAMs. Synthesis and place-and-route with Yosys
and nextpnr (Shah et al. 2019) use 4,454 of 5,280 logic cells, 8 of 30 block
RAMs and all 4 single-port RAMs, and close timing at 20 MHz on 5 placement
seeds (maximum frequency 21.8-22.5 MHz).

**Conformance.** A Python integer reference with the same arithmetic and
event order generates the expected class and all 20 readout accumulators for
every SHD test input; the testbench compares them with the cycle-accurate RTL.
With random weights scaled for 5% hidden spikes, the first full-test-set run
found 105 of 659 completed inputs with mismatching accumulators: when the only
hidden word that fired in a step was the last one read, its spikes were
pushed into the list in the same cycle in which the controller checked
whether the list was empty, and their readout synapses were skipped. After a
one-state fix (a bypass of the pipeline register), the RTL matches the
reference on all 2,264 test inputs, at 55,800 +/- 15,400 cycles per input
(2.8 ms at 20 MHz for 1 s of audio).

**The remaining gap.** The trained model and the core differ: the model
learns per-neuron leak shifts, carries an adaptation state, resets to zero and
wraps, while the core uses one fixed shift, no adaptation, a subtractive reset
and saturation. The core has run only random weights, so no accuracy is
claimed for it. No board, power or ASIC measurement was made.

## 8 Discussion and limitations

The main finding is about the benchmark rather than a mechanism: under
speaker-disjoint selection, published components tuned with care exceed the
published held-out-validation results by about 1.8 points, and committees and
distillation add a few tenths more. That gap is large relative to seed noise,
but three caveats bound it. The recipes benefited from an earlier,
test-informed phase of this project; validation on two speakers could not
choose among recipes, so the numbers above the rule-chosen pool are reported
side by side rather than selected; and the comparison with other papers mixes
protocols (Table 1). The place-tied layer is an honest null on accuracy with a
large reduction in first-layer memory and fan-out; for hardware this matters
only where the first layer dominates memory, which is not the case for our
second layer. Its motivating derivation made one correct qualitative
prediction (equivariance helps when warp augmentation is absent, exploratory)
and one wrong one (warp is redundant). Everything was measured on one dataset;
SSC and other front ends were not tested. Spread is reported over 3-7 seeds;
a sign-flip test on 6 pairs cannot reach p < 0.031.

## 9 Conclusion

Measured with whole held-out speakers and single test reads, re-tuned spiking
networks reach 95.6 +/- 0.2% (distilled single model) and 96.0% (five-member
committee) on SHD, short of the project's 96.5% target. A first layer tied
across cochlear place, derived from the dataset's cochlea model, matches the
dense layer with 373 times fewer first-layer synaptic parameters but does not
improve accuracy, and the derivation's prediction about warp augmentation
does not hold. The next steps are the two small-model finals that remain
unrun (about USD 1.5 of GPU time), training the integer model with the core's
exact arithmetic, and testing the place-tied layer on a second auditory
dataset.

## Data and code availability

SHD is available from https://zenkelab.org/datasets/. Code, per-seed result
files, run records and the scripts that produce every table and figure are in
the project repository: branch `research/esfa-sota` (large models, ablation,
this paper), `research/esfa-clean` (small model) and `research/esfa-silicon`
(core). `paper/REPRODUCE.md` maps each table and figure to its result files
and commands.

## Appendix A: additional figure and the excluded earlier phase

Figure A1 (`figures/fig_valtest.pdf`): validation (speakers 6 and 7) against
test accuracy for every split-mode model of Tables 2 and 4. Spearman
correlation 0.19 over the 24 pool models, 0.41 over all 45 split-mode models
including the ablation arms.

**Earlier phase (September to November 2026).** Before the protocol above, 63
cloud runs trained recurrent adaptive networks of 128-1,536 neurons per layer
for up to 700 epochs, reading the test file after every epoch, with a 5%
validation split drawn from training speakers (it saturates at 99-100%) and
committees whose members were chosen on test accuracy. Their fixed-rule
final-epoch readings (EMA weights with event-drop test-time augmentation) are
92.56 +/- 1.10% for a 512x2 recipe (8 seeds, maximum 94.61) and 93.12 +/-
0.73% for 1024x2 (5 seeds); committees reported at the time (up to 95.27%)
were selected on test. These numbers are indexed in `results/shd_legacy/` for
completeness and are not results of this paper.

## Appendix B: gated event/delta execution of spiking attention

The text of this appendix is `paper/sgfa_section.md` (copied unchanged from
the SpikeGated-FlashAttention repository, commit b185160).

## References

See `paper/refs.bib` and `paper/sgfa_refs.bib` (rendered in `paper/main.pdf`).
