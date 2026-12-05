# Study limitations

- Reference labels are local unique modes, rather than independently adjudicated diagnoses. Most retained cells have one annotation. A unique mode need not be a strict majority, and candidates with tied votes are excluded from the main evaluation.
- The local candidates have not been mapped to the canonical cells. Patient and slide identities are unverified, so the 111 filename groups cannot be described as 111 patients.
- Bootstrap intervals condition on the saved predictions. They do not include uncertainty from training, model selection or reference construction.
- Baselines differ in initialization, inputs, optimization and inference. The four RIVA-Net inference settings share weights and do not test removal of the context gate.
- The macro-F1 difference from PVTv2-B2 is inconclusive in the paired analysis. Recall is 5/178 for ASC-US and 23/260 for ASC-H.
- Lower ECE does not establish better probability scores or safe referral. Coverage within a reference class and accuracy among retained cells use different denominators.
- The 16 explanation cases are selected examples. They explain the plain model for the matching fold and seed 42 in FP32, rather than the final ensemble. Numerical checks and perturbation controls do not establish clinical validity.
- Inference timing repeats one cell after warmup. It does not measure cohort throughput or the time required to screen a slide.
- No independent external cohort, reader study, expert localization reference or prospective clinical evaluation is included.
