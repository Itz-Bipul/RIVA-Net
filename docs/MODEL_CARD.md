# Models

RIVA-Net uses a standard crop of 224 × 224 pixels and a context crop of 320 × 320 pixels resized to 256 × 256. Both views pass through the same ConvNeXt-Tiny encoder. A scalar gate controls the projected context feature before it is added to the standard feature. The model class is in `src/rivanet_repro/model.py`; its syntax tree hash matches the recorded source.

The shared set contains only the 15 RIVA-Net files (1.72 GB), covering five folds and three seeds. This set is available in the [Google Drive folder](https://drive.google.com/drive/folders/1ihmK4oOqCX0NmfHrkA1JMUL9gfOKG6BI) and has been checked against the original SHA-256 hashes. The baseline checkpoint files are retained locally. The checkpoint catalog contains **180 fitted models: 12 families × 5 folds × 3 seeds**. RIVA-Net and RIVA-Net-plain share weights. The other families are ResNet50, EfficientNetV2-S, MobileNetV3-Large, ConvNeXt-Tiny, Swin-Tiny, DINOv2, ViT-B16, DeiT-S, PVTv2-B2, MaxViT-T and CAHC-Net. Their source notebooks and recorded histories are included.

Each family retains its original checkpoint format and requires the corresponding architecture. The optional inference script supports RIVA-Net. The benchmark statistics for every family can be reproduced from the saved probabilities without loading model weights.

The models were trained using local categorical labels and groups based on filenames. Their intended use is retrospective research on cells with supplied centers. They do not provide slide detection, specimen adequacy assessment or a validated patient diagnosis. See [RESEARCH_LIMITATIONS.md](RESEARCH_LIMITATIONS.md).

`config/model_protocols.json` records the model and training settings. The original pretrained revisions were not fully recorded. Licenses for the contributors' fine-tuning contributions, the RIVA data and pretrained components are described separately in `LICENSES/WEIGHTS_NOTICE.txt` and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
