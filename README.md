# Mid-Circuit Measurement in a Noisy Hybrid Quantum-Classical Neural Network

A PennyLane/PyTorch experiment on how mid-circuit measurement (MCM) behaves in a hybrid quantum-classical neural network as simulated noise increases. For each noise level, the question is how many of the circuit's layers should use MCM.

I wrote the code and ran the experiments for an end-of-course research project in my sophomore-year AP Computer Science A class, with my classmate Swarit.

## The model

Task: classify handwritten 0s and 1s from the scikit-learn digits dataset (360 images, 8x8 pixels). 320 are used for training and 40 are held out for testing, with a fixed split (seed 43).

1. A classical linear layer maps the 64 pixel features to 6 values (`tanh` scaled by pi).
2. A 6-qubit circuit takes those 6 values as Y-rotation angles, then applies 3 layers of `BasicEntanglerLayers`.
3. After each layer, a depolarizing channel with error probability `noise` is applied to every qubit.
4. A final classical layer maps the 6 qubit expectation values (Pauli Z) to 2 classes.

**Mid-circuit measurement.** Before each layer listed in `mcm_layers`, qubit 5 is measured and reset to 0, and the result conditionally flips (Pauli X) its two ring neighbors, qubits 4 and 0. The measured qubit acts like an ancilla embedded in the layer.

The circuit runs on PennyLane's `default.mixed` simulator, since noise channels need density matrices. Each MCM adds one extra wire.

## Training

Adam (learning rate 0.01), mini-batches of 3 images, gradient clipping at 1.0. One training "round" is 7 mini-batches (21 images), and training runs 15 rounds, so the model sees 315 training images once. Five seeds (10, 20, 30, 40, 50) are used per setting.

## Run it

    pip install -r requirements.txt
    python run.py

For each seed, `run.py` trains a model, prints the loss after each round, and prints the test accuracy.

To change a setting, edit these two lines at the top of `hybrid_model.py` before running:

    noise=0.1            # depolarizing error probability per qubit
    mcm_layers={0}       # layers that use MCM, e.g. {0}, {0,1}, {0,1,2}, or set()

I ran each combination by hand, so there is no sweep script. MCM on three layers takes a few minutes per seed on a laptop.

## Reading the results

Accuracy on this task is near 100% in almost every setting, so it cannot separate the settings. We measured ideal MCM by how close the loss curve was to 0 once accuracy hit near 100%. The printed loss is that of the last mini-batch in each round (3 images), so it is noisy.

## Limitations

- The task (0 vs 1) is easy by design, since the focus was MCM, not classification.
- Noise is simulated with depolarizing channels, not real hardware.
- The 5 trials per setting differ only in the random seed.

## Acknowledgments

Swarit was my partner on the original project, proposing noise as an independent variable and making the project presentation and website. I did all the coding and experimentation. The model, experiments, and analysis were conducted by me. Claude wrote this README, and I verified its accuracy.

License: MIT.
