# GradLens

Train a configurable scalar-output MLP and inspect gradient norms, loss, weight means and RMS, threshold flags, and global norm clipping. The full-batch example compares ReLU and tanh on the same seeded regression data and initialization.

Use Python 3.11+ with no extra dependencies. Run `python gradlens.py` for a measured comparison or `python -m unittest discover -v` for verification.

`gradlens.py` contains the MLP, explicit backpropagation, diagnostics, and demo. `test_gradlens.py` checks a known analytical gradient, clipping, and learning. Flags describe configured thresholds and are heuristic. Reported loss is training loss, with no generalization or acceleration claims.

## differentiate scalar graphs in reverse order

Use Scalar operands to check small gradient calculations alongside the MLP. Each edge stores a local derivative. Reverse postorder ensures all downstream contributions arrive before propagation. Repeated operands contribute once per edge. Each backward call starts fresh on the reachable graph.

Run with Python 3.10+ from the repository root.

~~~sh
python -c "from scalar import Scalar; x=Scalar(0.5); (x*x).tanh().backward(); print(x.grad)"
python -m unittest
~~~
