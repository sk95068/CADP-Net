# CADP-Net: Modeling Anatomical Disagreement and Analyzing Uncertainty Propagation in Multi-Annotator Segmentation

Source code and historical experiment notebooks for CADP-Net.

## Dataset and execution

Obtain RIGA from https://doi.org/10.7302/Z23R0R29. Arrange the dataset under `DiscRegion` with `Image`, `FinalLabel`, and `Rater1` through `Rater6`, retaining the original dataset subdirectories. See the dataset loader for file conventions.

The recorded consolidated experiments used Python 3.13.16 and PyTorch 2.14.1+cu130 on a Tesla T4. Run from the repository root or add it to PYTHONPATH. Adjust local paths and pretrained backbone settings before execution. Historical notebooks may require original prediction caches or full training checkpoints. They have not been runtime-tested after packaging.

The companion experimental data and trained weights archives contain the numerical results and exported model state dictionaries. Initialize the corresponding architecture before loading the weights. Original RIGA images are not included.

## Attribution

This implementation is derived from PADL (https://github.com/Merrical/PADL), by Zehui Liao and colleagues. The original MIT license is retained.
