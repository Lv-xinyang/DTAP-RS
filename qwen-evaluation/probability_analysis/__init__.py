"""
Probability Distribution Analysis Package

DocVQA 概率分布分析工具包

Author: DTAP Team
Date: 2025-03-25
"""

from .core_metrics import *
from .docvqa_loader import *
from .visualizations import *
from .generate_tables import *

__version__ = "1.0.0"
__all__ = [
    'DocVQAProbabilityAnalyzer',
    'generate_all_figures',
    'generate_all_tables',
]
