# GradLens

Train a configurable scalar-output MLP and inspect gradient norms, loss, weight means and RMS, threshold flags, and global norm clipping. The full-batch example compares ReLU and tanh on the same seeded regression data and initialization.

Use Python 3.11+ with no extra dependencies. Run `python gradlens.py` for a measured comparison or `python -m unittest discover -v` for verification.

`gradlens.py` contains the MLP, explicit backpropagation, diagnostics, and demo. `test_gradlens.py` checks a known analytical gradient, clipping, and learning. Flags describe configured thresholds and are heuristic. Reported loss is training loss, with no generalization or acceleration claims.
