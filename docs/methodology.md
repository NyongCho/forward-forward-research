# Separating image and label computation

The June 28–29 project notes ask whether the positive and negative cases can share the work of processing an image. The July 1 snapshot contains a concrete implementation. The following comparison describes the saved code.

## Prediction

1. In [the baseline](../baseline/FF2.py), `Net.predict` loops over all ten MNIST labels. It overlays a label on the input and runs the resulting image through the network for each candidate.
2. In [the separated model](../separated-forward/FF2_seperate_model.py), `Net.predict` runs the image through the stack once and stores the output of each layer. A separate projection maps each one-hot label to a vector of the same width as the corresponding image features.
3. At each layer, the model adds the image and label vectors. The mean of the squared components gives the layer's goodness score. The saved predictor sums those scores over all layers and selects the label with the highest total.

The saved [training script](../separated-forward/FF2_seperate.py) uses a 784-dimensional input and three 500-unit hidden layers. Label projections and scoring still run for every candidate. Counting image passes alone does not establish an end-to-end speedup.

## Training

The script samples an incorrect label for each image. The model reuses the same image activations for the correct and incorrect labels. Each layer has its own image and label optimizers. The loss encourages positive goodness above 2 and negative goodness below 2.

## Running the archived code

The source was inspected without running training. The ZIP did not include a pinned Python environment. The separated experiment imports PyTorch with CUDA, torchvision, NumPy, Matplotlib, tqdm and GPUtil. Its batch sizes are 50,000 training images and 10,000 test images. The loader can download MNIST.

The July 1 package imports `MNIST_LOADER` without including it. The June 27 [loader](../layer-analysis/MNIST_LOADER.py) exposes the expected function and arguments. Its exact version at the time of the July experiment is unknown. To use this candidate on Linux with the dependencies installed, start at the repository root and use a separate working directory for the output.

```sh
repo=$(pwd)
work=$(mktemp -d)
cd "$work" || exit 1
PYTHONPATH="$repo/layer-analysis" python3 "$repo/separated-forward/FF2_seperate.py"
```

The OOD scripts refer to project modules named `datasets`, `datasets_OOD`, `CustomLoss` and `modeldummy` that were absent from the source archive. They also reference local checkpoint paths. The original Windows-style paths in [test_OOD_ff.py](../ood-detection/test_OOD_ff.py) can produce Python escape-sequence warnings. These scripts are incomplete as a standalone experiment.
