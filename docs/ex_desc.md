Do audio explanations pass the tests that image explanations failed?
In vision, many attribution maps failed basic tests: they stayed the same when the model's weights were randomized, changed under an input shift the model ignores, followed the input rather than the decision, and disagreed with each other. Audio ported the methods and almost none of the tests. You will build the battery, run it on public audio classifiers of three architectures with the transformations that matter for audio (time shift, gain, resampling, codec), and publish the table of what passes.
verificationcourse form: verification of published tests on new models, with a software packagecompute: one workstation GPU
The question
Which attribution methods, on which audio architectures, pass model randomization, time-shift equivariance, gain and codec invariance, the loudness confound and the agreement test, and do the vision failures repeat in audio?
What is known
The randomization tests (2018), input invariance (2017), the image-recovery finding (2018), the rank-one result for modified backpropagation (2020), the normalization dependence of the randomization verdict (2021), the disagreement problem (2022) and the reliability tests for metrics (2020, 2023) make up the battery. On audio, LRP, LIME with source separation and listenable maps were ported, and one 2026 framework uses band deletion as a faithfulness test. A 2026 preprint shows that inaudible perturbations move the maps of deepfake detectors while predictions stand. No audio paper runs the battery.
Terms used
model randomization
replace the weights layer by layer with random values and measure how much the map changes. A map that stays put does not depend on the model.
equivariance
the map of a shifted clip should be the shifted map. The violation is compared with the model's own prediction change.
loudness confound
the correlation of a map with the log-magnitude spectrogram or onset strength.
First steps
Pick a SONICS detector and a sound event tagger and four methods. Compute maps for fifty clips on a common grid.
Run cascading randomization on one model, with and without map normalization, and plot the curve.
Write down the refuting result.
Plan
Write the package: one interface per test, each with its random control, and the normalization choices exposed as parameters.
Run the grid: three architectures (a convolutional spectrogram model, a patch transformer, a self-supervised waveform model), two tasks, five methods, 300 clips, bootstrap intervals.
Run the reliability checks on the similarity and faithfulness measures the battery itself uses.
Write the pass-and-fail table per method, architecture and test, with a column that says whether the vision result repeats. Release the package with the table.
What you deliver
You deliver a tested package that anyone can run on a new audio model, the pass-and-fail table across thirty model-and-method pairs with intervals, the reliability verdict on the measures, and the comparison with vision. If everything passes, you have the first audio battery with a clean bill of health, and the package is still the deliverable.
What would refute it
Every method passes every test on every model within the noise of the random control.
Where the paper could go
ICASSP. Interspeech. WASPAA. A workshop on explainable machine learning.
What you need
Public checkpoints of a SONICS detector, the Audio Spectrogram Transformer, PANNs and a wav2vec 2.0 model. SONICS and ESC-50. Captum, Zennit, Quantus. One GPU, inference only.
Compute
one workstation GPU
Watch out for
The randomization verdict changes with normalization and similarity measure. Report both. Padding confounds shift equivariance. Use the centre of long clips. Mark a method missing for an architecture as unavailable, never as failing.
Read first
Sanity Checks for Saliency Maps (arXiv:1810.03292)
https://arxiv.org/abs/1810.03292
The (Un)reliability of saliency methods (arXiv:1711.00867) https://arxiv.org/abs/1711.00867
When Explanations Lie: Why Many Modified BP Attributions Fail (arXiv:1912.09818)
https://arxiv.org/abs/1912.09818
Investigating sanity checks for saliency maps with image and text classification 
(arXiv:2106.07475)
https://arxiv.org/abs/2106.07475
The Disagreement Problem in Explainable Machine Learning: A Practitioner's Perspective (arXiv:2202.01602)
https://arxiv.org/abs/2202.01602
Sanity Checks for Saliency Metrics (arXiv:1912.01451)
https://arxiv.org/abs/1912.01451
The Meta-Evaluation Problem in Explainable AI: Identifying Reliable Estimators with MetaQuantus (arXiv:2302.07265)
https://arxiv.org/abs/2302.07265
Listenable Maps for Audio Classifiers (arXiv:2403.13086)
https://arxiv.org/abs/2403.13086
A Framework for Evaluating Faithfulness in Explainable AI for Machine Anomalous Sound Detection (arXiv:2601.19017)
https://arxiv.org/abs/2601.19017
The Perceived Fragility of Explanations in Audio Models: Manipulation of Attribution with Unchanged Predictions (arXiv:2606.14466)
https://arxiv.org/abs/2606.14466
