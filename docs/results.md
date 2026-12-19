# Recorded MNIST results

These are historical observations transcribed from the team's experiment notes. No training or evaluation was rerun for this archive.

## Which layers contributed to prediction?

The July 3–4 notes record two sets of layer selections for the separated model. Accuracy values below are the recorded fractions converted to percentages. The notes do not specify the split for these entries or whether the displayed epochs were selected by the same rule.

| Hidden layer widths | Layers scored | Epoch | Recorded accuracy |
| --- | --- | ---: | ---: |
| 100, 100 | Both | 1000 | 91.51% |
| 100, 100 | First | 996 | 91.24% |
| 100, 100 | Second | 994 | 91.75% |
| 500, 500, 500 | All three | 947 | 92.24% |
| 500, 500, 500 | First | 990 | 91.04% |
| 500, 500, 500 | Second | 992 | 92.32% |
| 500, 500, 500 | Third | 997 | 92.70% |
| 500, 500, 500 | Second and third | 979 | 92.55% |

In the three-layer experiment, scoring only the third layer gave the highest recorded accuracy, 0.46 percentage points above scoring all three. The epochs differ and repeated runs were not documented for this comparison. The surviving [predictor](../separated-forward/FF2_seperate_model.py) sums all layers. The project notes preserve additional variants beyond that snapshot.

## Earlier depth comparison

A separate comparison in the same notes reports test accuracy of 91.85% for a single 500-unit hidden layer and 93.83% for two 500-unit hidden layers. This experiment changes network depth. The table above changes which layers contribute scores within a network.

Source: the team's `07-03~04.docx` experiment notes, sections 1–3. The original shared document is excluded from this repository.
