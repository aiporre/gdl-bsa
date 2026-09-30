# bsa.clib — C extension wrappers

Build the C extension in-place:

```bash
python setup.py build_ext --inplace --force
```

Usage notes
- Import PyTorch before loading the wrappers to ensure proper CUDA/Tensor handling.
- Two interfaces are provided:
  - Functional helpers: edge_to_face_tensors, edge_to_face_arrays
  - Object wrapper: EdgeToFace (select tensor or numpy output via a flag)

Examples

```python
import torch  # import torch before importing the extension
from bsa.clib import edge_to_face_tensors, edge_to_face_arrays
# or the wrapper
from bsa.clib import EdgeToFace

# Using the wrapper to select tensor or numpy array output:
etf = EdgeToFace(use_tensor=True)   # outputs torch tensors
etf = EdgeToFace(use_tensor=False)  # outputs numpy arrays
```

Versions / environment
- Current version: 0.1.0
- Tested with: Python 3.10, PyTorch 2.3.x, CUDA 11.8, GCC 11.4.0

Notes
- If you encounter import or ABI errors, ensure PyTorch and your C compiler/CUDA toolchain are compatible.
