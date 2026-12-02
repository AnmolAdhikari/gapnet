"""gapnet: an interpretable neural network that finds how feature effects differ between groups.

Built on Keras 3, so it runs on TensorFlow, PyTorch or JAX.

>>> from gapnet import GapNet, make_example
>>> df = make_example()
>>> model = GapNet(group="region").fit(df, target="passed")
>>> print(model.summary())
"""

from ._core import GapNet
from ._data import make_example

__version__ = "0.1.0"
__all__ = ["GapNet", "make_example", "__version__"]
