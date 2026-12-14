"""
Generic 5-Stage Photogrammetry, 3D Mesh Reconstruction, Damage Inspection,
and Metrology Pipeline for user-uploaded multi-view image datasets.

Completely decoupled from the Amb Temple SV-H3D research pipeline so existing
research scripts and published experiment results remain untouched.
"""

from src.generic_pipeline.reconstructor import GenericVirsa3DPipeline

__all__ = ["GenericVirsa3DPipeline"]
