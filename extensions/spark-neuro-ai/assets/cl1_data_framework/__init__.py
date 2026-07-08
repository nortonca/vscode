"""General CL1 native-HDF5 data framework.

This package is intentionally separate from the BioLLM trainer path. It creates
and validates native HDF5 data products for real CL1 recordings and explicitly
labeled synthetic recordings, then provides preprocessing adapters for downstream
ML stacks.
"""

from .hdf5_schema import SCHEMA_VERSION, validate_recording

__all__ = ["SCHEMA_VERSION", "validate_recording"]
