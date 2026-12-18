"""VedaQuery: Specialized Digital Humanities RAG & Research Platform."""

import os

# Prevent Windows OpenMP / DLL loader collision between PyTorch (CUDA) and FAISS-CPU:
# 1) Allow OpenMP runtime coexistence on Windows.
# 2) Pre-load faiss before torch is imported anywhere in the process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import numpy  # noqa: F401 - initialize NumPy DLLs before FAISS on Windows
    import faiss  # noqa: F401
except Exception:
    pass

__version__ = "0.1.0"

