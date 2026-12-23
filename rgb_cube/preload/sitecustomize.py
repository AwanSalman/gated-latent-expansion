# Load triton (bundled LLVM) before Mesa GL loads the system LLVM; otherwise the process segfaults.
try:
    import triton  # noqa: F401
except Exception:
    pass
