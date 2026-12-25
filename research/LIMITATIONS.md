# Limitations

- **Small sample.** 50 schizophrenia participants in total, 7 in validation and 8 in the test set. One validation participant changes sensitivity by about 14 percentage points.
- **Optimistic validation results.** Checkpoints and the learning rate were chosen on the same 26 participants used to report them.
- **No external validation.** All data come from one US study. Results do not establish performance at other sites or in African populations. Africa is relevant here as a motivation for low-cost, accessible research computing.
- **Possible spurious features.** Images were not skull-stripped or bias-corrected, so the model can see scalp, neck, background and scanner-related intensity patterns. Half of the schizophrenia group was scanned on scanner 35426, against 18% of controls, and image ghosting is marked in 40% against 12%. Age and sex also differ ([table](DATA_PROVENANCE.md)). None of these is controlled, so part of the measured performance could come from scanner or image quality.
- **Slice labels are weak.** Every slice carries its participant's diagnosis, including slices with little or no brain. Slices from one participant are not independent.
- **One split.** Training seeds vary; the participant split does not.
- **Cross-sectional group classification.** The study does not test early detection, prognosis or differential diagnosis, and it supports no clinical use.
