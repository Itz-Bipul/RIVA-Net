# Data and reference construction

The original RIVA images and annotations are linked through the creators' DOI. Annotation marks, canonical cells and the local candidate clusters are different units. The local manifest contains 26,158 marks that form 16,211 candidates. Excluding 1,345 ties leaves 14,866 cells with a unique modal label. These candidates have not been mapped to the canonical cells reported in the dataset paper.

`data/metadata/` contains the original local CSV files. Paths from the earlier research computer are retained as metadata; the analysis uses image IDs and paths within this repository. `data/inputs/` contains compressed copies of the 256 original analysis inputs, including predictions for each seed and training histories. `config/legacy_input_manifest.json` maps these files to their original names and hashes. Decompression restores their original bytes.

`data/predictions/` contains corrected out-of-fold and calibrated outputs for all 13 pipelines and four RIVA-Net inference settings. There are 193,258 pipeline and cell combinations (13 × 14,866), with one ensemble prediction for each cell in its test fold. Confidence, predicted labels and entropy were recalculated from the probability vectors. The correction record is included in the original analysis tables.

`scripts/reconstruct_reference.py` checks annotation membership, centroids and modal targets for every local candidate. `scripts/verify_inference_order.py` recovers augmentation probabilities and calculates prior adjustment from the saved seed vectors and development parameters. It does not select new parameters or run a model.

The original patient, slide and specimen identity fields are empty. The 111 filename groups therefore do not establish patient independence. Historical soft target and reliability fields are retained for earlier methods; the final model uses the hard modal target.

The image crops and other material derived from the data retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. Source code from the RIVA creators is linked separately and is not included under this package's MIT license.
