# Third party material and licenses

The MIT license covers the contributors' original software and documentation. It does not relicense RIVA images and annotations, derived data and figures, fitted checkpoints, pretrained components or other third party material. The data and model notices in `LICENSES/` apply separately.

## RIVA data

The images and annotations were created by Perez Bianchi et al., **RIVA: An Image Dataset of Conventional Pap Smear Cytology with Multiple Independent Annotations**, Scientific Data 12, 1991 (2025), DOI [10.1038/s41597-025-06280-2](https://doi.org/10.1038/s41597-025-06280-2). The source data are available from [Zenodo](https://doi.org/10.5281/zenodo.17288879).

The image and annotation license files specify **CC BY-NC 4.0**. The full license is in `LICENSES/RIVA_DATA_CC_BY_NC_4.0.txt`. The source portal also describes the terms on [its terms page](https://beta-digitalpapsdb.exactas.uba.ar/terms%26conditions).

This study applied local greedy clustering, label normalization, tie exclusion, cropping, resizing and padding. It also calculated probabilities and attribution maps. The 16,211 local candidates are distinct from the canonical inventory of 15,949 cells. Empty patient, slide and specimen fields do not establish biological identity. The example images are saved RIVA crops.

## Source code and pretrained models

The dataset creators' [RIVA repository](https://github.com/LIA-DiTella/RIVA) is described as GPL-3.0 in the dataset paper. This package links to it and does not include its canonical clustering code under the MIT license. The local greedy reconstruction comes from this study's own notebook and differs from the canonical MeanShift procedure.

PyTorch, torchvision, timm, NumPy, pandas, SciPy, scikit-learn, Matplotlib and Pillow retain their own licenses. They are installed as dependencies. `config/model_protocols.json` lists the requested model initializations; immutable revisions of all original pretrained weights were not recorded. Upstream terms still apply to pretrained components. `LICENSES/WEIGHTS_NOTICE.txt` covers only rights held by the study contributors.
