"""
智能手机电池连续时间模型
一个完整的二阶RC电池模型，包含参数辨识、仿真、敏感性分析和可视化
"""

from .battery_parameter_identifier import BatteryParameterIdentifier
from .battery_core import SmartphoneBatteryModel
from .sensitivity_analyzer import SensitivityAnalyzer
from .visualization_tools import VisualizationTools

__version__ = "1.0.0"
__author__ = "基于用户需求开发"
__date__ = "2026年"

__all__ = [
    "BatteryParameterIdentifier",
    "SmartphoneBatteryModel",
    "SensitivityAnalyzer",
    "VisualizationTools"
]