# Data files

`data/metadata/` contains the cell and annotation manifests, image inventory and stored fold assignments. The local reference procedure groups 26,158 marks into 16,211 candidates. Excluding 1,345 tied candidates leaves 14,866 cells with a unique modal label. `group_id` comes from source filenames. Original path fields are retained as metadata; the tools locate images by image ID.

`data/inputs/` contains compressed copies of 256 original analysis inputs, including predictions for each seed and training histories. `config/legacy_input_manifest.json` maps each file to its original name and SHA-256. Decompression restores its original bytes.

`data/predictions/` contains the corrected probabilities for 13 pipelines and four RIVA-Net inference settings. Each pipeline has one ensemble prediction for each cell in its test fold. Predicted labels, confidence and entropy are calculated from the probability vectors.

`data/calibration/` stores the existing temperatures and prior adjustment parameters. `data/xai/` stores the attribution arrays; `data/crops/` contains the paired inputs for the 16 selected cells.

`scripts/reconstruct_reference.py` checks each candidate's annotation membership, centroid and modal label. `scripts/verify_inference_order.py` checks aggregation and prior adjustment using the saved seed probabilities.

Source data and derived material retain the licenses described in [third party notices](THIRD_PARTY_NOTICES.md).
