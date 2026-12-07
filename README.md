# Detecting CTCF depletion from 3D chromosome traces

**Kota Suzuki · Stanford CS224W · individual modeling contribution**

Can the contacts in a chromosome reveal whether a cell was depleted of CTCF, a protein involved in organizing DNA loops? I built a pairwise graph neural network in PyTorch to test this using published imaging data from mouse embryonic stem cells.

The microscope does not detect every targeted locus in every trace. A classifier could use those gaps as evidence of treatment. I paired untreated and depleted traces from the same experimental run and kept the same visible loci in each counterpart. With this control, the final model classified **20 of 22 held-out groups of 50 traces correctly (90.9%, AUROC 0.992)**. These traces came from runs represented during training. When an entire run was held out during development, accuracy averaged **68.7%** across the three runs.

[Read the short research report](REPORT.md) · [Inspect the PyTorch model](chromatin/model.py) · [View the aggregate results](results/reference.json)

## Reproduce the result

From this directory, using Python 3.13 on a CPU:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m pytest -q
python reproduce.py
```

The downloader fetches six public tables (62 MB total) to `data/hafner2023/` and verifies each SHA-256 checksum. To use existing downloads, pass `--data-dir /path/to/tables` to the reproduction script. It retrains three seeds, selects the cutoff on reserved training bags, and prints validation and test metrics beside their archived values. Floating-point results can vary across platforms. To repeat a development transfer experiment, run `python reproduce.py --hold-out-run 1` and substitute 2 or 3 for the other runs.

## Data and attribution

Hafner, Park and colleagues in the Boettiger lab generated the measurements. My contribution covers graph construction, matching, modeling and evaluation. The six file accessions and their checksums are in the [data manifest](scripts/data_sha256.json). The two 4DN records list the biological and technical replicates. [Untreated experiment](https://data.4dnucleome.org/experiment-set-replicates/4DNESJ3TXVIR/) · [CTCF-depleted experiment](https://data.4dnucleome.org/experiment-set-replicates/4DNES2KX6HQ5/) · [Hafner et al., Molecular Cell (2023)](https://doi.org/10.1016/j.molcel.2023.04.008)

The MIT license covers the original project software. The 4D Nucleome Data Portal distributes the source measurements and provides citation guidance. [Software license](LICENSE) · [4DN data-use FAQ](https://data.4dnucleome.org/help/user-guide/faq) · [Reiff et al., Nature Communications (2022)](https://doi.org/10.1038/s41467-022-29697-4)
