"""
模块1: 参数辨识模块 (基于南京大学论文方法)
参考: 吴小慧, 张兴敢. 锂电池二阶RC等效电路模型参数辨识. 南京大学学报, 2020.
"""

import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from scipy.optimize import least_squares
import warnings
warnings.filterwarnings('ignore')


class BatteryParameterIdentifier:
    """
    基于南京大学论文方法的二阶RC模型参数辨识器
    功能: 从实验数据辨识电池模型的物理参数

    主要方法:
    1. fit_ocv_soc_curve() - 拟合OCV-SOC关系曲线
    2. identify_R0_from_pulse() - 从脉冲数据辨识欧姆内阻R0
    3. identify_RC_from_rebound() - 从电压回弹阶段辨识极化参数
    4. build_soc_dependent_curves() - 构建SOC依赖的参数曲线
    """

    def __init__(self):
        # 初始化参数曲线
        self.ocv_soc_curve = None  # OCV-SOC关系曲线
        self.R0_soc_curve = None   # 欧姆内阻R0随SOC变化曲线
        self.R1_soc_curve = None   # 快极化电阻R1随SOC变化曲线
        self.R2_soc_curve = None   # 慢极化电阻R2随SOC变化曲线
        self.C1_soc_curve = None   # 快极化电容C1随SOC变化曲线
        self.C2_soc_curve = None   # 慢极化电容C2随SOC变化曲线

    def fit_ocv_soc_curve(self, soc_points, ocv_points):
        """
        功能: 拟合OCV-SOC关系曲线
        输入: soc_points - SOC点数组 (0-1)
              ocv_points - 对应SOC的开路电压数组
        输出: 拟合好的OCV-SOC函数
        """
        self.ocv_soc_curve = CubicSpline(soc_points, ocv_points)
        return self.ocv_soc_curve

    def identify_ocv_from_pulse_test(self, soc_points, ocv_points):
        """
        功能: 从脉冲测试数据拟合OCV-SOC曲线
        输入: soc_points - SOC点数组
              ocv_points - 静置后的稳定电压数组
        输出: OCV-SOC曲线函数
        """
        return self.fit_ocv_soc_curve(soc_points, ocv_points)

    def identify_R0_from_pulse(self, voltage_data, current, time_data):
        """
        功能: 从脉冲数据辨识欧姆内阻R0
        方法: 使用论文公式(3): R0 = (V0(0-) - V0(0+)) / I
        输入: voltage_data - 电压数据数组
              current - 电流数据数组
              time_data - 时间数据数组
        输出: R0值 (欧姆)
        """
        # 找到电流突变点
        current_diff = np.diff(current)
        jump_idx = np.argmax(np.abs(current_diff))

        # 计算突变前后的电压差
        V_before = voltage_data[jump_idx]
        V_after = voltage_data[jump_idx + 1]
        I_jump = current[jump_idx + 1] - current[jump_idx]

        if abs(I_jump) > 1e-6:
            R0 = abs(V_before - V_after) / abs(I_jump)
        else:
            R0 = 0.01  # 默认值

        return R0

    def identify_RC_from_rebound(self, soc, current, voltage_data, time_data, ocv):
        """
        功能: 从电压回弹阶段辨识R1, R2, C1, C2
        方法: 使用论文公式(14)和(17)，基于LM算法优化

        输入:
            soc: 当前SOC (0-1)
            current: 放电电流 (A), 回弹阶段为0
            voltage_data: 回弹阶段电压数据数组
            time_data: 回弹阶段时间数据数组 (起始为0)
            ocv: 当前SOC对应的开路电压

        输出: R1, R2, C1, C2 (优化后的参数)
        """
        V_start = voltage_data[0]
        I_discharge = current  # 放电结束前的电流

        # 1. 计算R1+R2 (论文公式19)
        R_total = (ocv - V_start) / abs(I_discharge) if abs(I_discharge) > 1e-6 else 0.01

        # 2. 计算初始值 (论文公式7,10,12)
        t_idx = np.argmin(np.abs(time_data - 10))
        if t_idx >= len(time_data):
            t_idx = len(time_data) - 1

        V_t = voltage_data[t_idx]
        t_val = time_data[t_idx]

        # 计算C相关项 (论文公式11简化)
        if abs(I_discharge) > 1e-6 and t_val > 1e-6:
            C_approx = (ocv - V_t) / (abs(I_discharge) * t_val)
        else:
            C_approx = 1000

        # 初始值设定 (论文公式12)
        R_init = R_total / 2
        C_init = 2 * t_val / C_approx if C_approx > 1e-6 else 2000

        x0 = np.array([R_init, R_init, C_init, C_init])

        # 3. 定义优化函数 (论文公式14改进版)
        def error_func(x):
            R1, R2, C1, C2 = x
            # 回弹阶段电压模型 (论文公式17)
            tau1 = R1 * C1
            tau2 = R2 * C2
            model_voltage = ocv - I_discharge * R1 * np.exp(-time_data / tau1) \
                                     - I_discharge * R2 * np.exp(-time_data / tau2)

            # 论文改进的目标函数: 除以电流避免小电流问题
            if abs(I_discharge) > 1e-6:
                return (model_voltage - voltage_data) / abs(I_discharge)
            else:
                return model_voltage - voltage_data

        # 4. 使用LM算法优化
        bounds = ([1e-6, 1e-6, 10, 10], [0.1, 0.1, 1e5, 1e5])
        result = least_squares(error_func, x0, bounds=bounds, method='trf',
                              ftol=1e-10, xtol=1e-10, max_nfev=1000)

        R1_opt, R2_opt, C1_opt, C2_opt = result.x

        # 确保参数为正
        R1_opt = max(R1_opt, 1e-6)
        R2_opt = max(R2_opt, 1e-6)
        C1_opt = max(C1_opt, 1)
        C2_opt = max(C2_opt, 1)

        return R1_opt, R2_opt, C1_opt, C2_opt

    def build_soc_dependent_curves(self, soc_points, R0_list, R1_list, R2_list, C1_list, C2_list):
        """
        功能: 构建SOC依赖的参数曲线
        输入: soc_points - SOC点数组
              R0_list, R1_list, R2_list, C1_list, C2_list - 对应SOC的参数列表
        输出: 参数曲线字典
        """
        self.R0_soc_curve = CubicSpline(soc_points, R0_list)
        self.R1_soc_curve = CubicSpline(soc_points, R1_list)
        self.R2_soc_curve = CubicSpline(soc_points, R2_list)
        self.C1_soc_curve = CubicSpline(soc_points, C1_list)
        self.C2_soc_curve = CubicSpline(soc_points, C2_list)

        return {
            'R0': self.R0_soc_curve,
            'R1': self.R1_soc_curve,
            'R2': self.R2_soc_curve,
            'C1': self.C1_soc_curve,
            'C2': self.C2_soc_curve
        }