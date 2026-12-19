# Forward-Forward research

**English** · [한국어](README.ko.md) &nbsp; | &nbsp; Sejong University · Summer 2023

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-C24129?style=flat&logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-527A10?style=flat&logo=nvidia&logoColor=white)

Can a classifier score ten candidate digits without processing the same image ten times? Our team explored that question on MNIST using PyTorch. The [separated model](separated-forward/FF2_seperate_model.py) computes image features once, then combines them with a representation of each candidate label.

> **Reconstructed archive · December 20, 2026.** The original shared Google Drive export contained source files and experiment notes but no Git history. The eight commits dated June 26 to July 19, 2023 are reconstructed snapshots. Their dates come from file modification metadata. The commit messages, directory layout and documentation were created during archival.

[Method](docs/methodology.md) · [Experiment results](docs/results.md) · [File inventory](docs/inventory.md) · [Retrospective in Korean](https://nyongcho.github.io/posts/ff-algorithm-machine-learning-ml-backprop/)

## Experiment map

| Snapshot date | Directory | Contents |
| --- | --- | --- |
| June 26 | [baseline](baseline/) | Backpropagation and Forward-Forward classifiers for MNIST |
| June 27 | [layer-analysis](layer-analysis/) | Layer-wise goodness scores and a shared MNIST loader |
| June 28–29 | [baseline/ff-carlo](baseline/ff-carlo/) | A second implementation and comparison scripts |
| July 1 | [separated-forward](separated-forward/) | Separate image and label paths for training and prediction |
| July 5 | [gan-experiments](gan-experiments/) | A conventional GAN and a variant with a Forward-Forward discriminator |
| July 18–19 | [ood-detection](ood-detection/) | Follow-up experiments on out-of-distribution detection |

The archive preserves all 22 Python files byte for byte, including original spellings such as `seperate`. The [method notes](docs/methodology.md#running-the-archived-code) cover the MNIST loader, CUDA requirements, and missing OOD modules. The original environment was not preserved and the experiments have not been rerun.

## How the history was reconstructed

- Each day represented in the source metadata has one commit. Both Git dates use the latest source modification time in that group, to the second. The archive commit for documentation uses the actual reconstruction date.
- **13 files** had NTFS last-write timestamps. These were converted from UTC to Korea Standard Time (UTC+09:00).
- **9 files** in `FF-carlo.zip` and `ff-ood/` had only ZIP clock values. These were interpreted as KST without changing the recorded clock time. The original time zones are unknown.
- The team's reports describe experiments as early as June 22. Only surviving source files determine the snapshot dates. No intermediate file revisions were inferred.
- The Git identity identifies the archivist. The team shared code and consulted external implementations. File timestamps do not establish individual authorship or the exact times of the experiments.

The [inventory](docs/inventory.md) maps every file to its source package. To verify the source bytes from the repository root, run `sha256sum -c docs/SHA256SUMS`. The archive omits personal reports, administrative material, datasets, checkpoints and generated files.

## References and attribution

- Geoffrey Hinton, [The Forward-Forward Algorithm: Some Preliminary Investigations](https://arxiv.org/abs/2212.13345).
- [baseline/FF2.py](baseline/FF2.py) credits [Mohammad Pezeshki's implementation](https://github.com/mohammadpz/pytorch_forward_forward) and modifications by Vivek V Patel. Its original header is preserved.
- The team's reference list also identifies [PyTorch's MNIST example](https://github.com/pytorch/examples/tree/main/mnist_forward_forward) and [Carlo Alberto Barbano's implementation](https://github.com/carloalbertobarbano/forward-forward-pytorch).

This archive does not assign a blanket license to team or third-party code. Review the original permissions and notices before redistribution.
