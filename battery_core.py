"""
模块2: 主电池模型模块
智能手机电池完整模型 - 二阶RC等效电路
功能: 模拟电池在多种使用场景下的行为
"""

from .battery_parameter_identifier import BatteryParameterIdentifier
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d


class SmartphoneBatteryModel:
    """
    智能手机电池完整模型 - 二阶RC等效电路
    功能: 模拟电池在多种使用场景下的行为

    模型组成:
    1. 二阶RC等效电路模型 (电学模型)
    2. 集总参数热模型 (热学模型)
    3. 老化模型 (寿命模型)
    4. 功耗场景模型 (使用模型)
    """

    def __init__(self, param_identifier=None):
        # ==================== 导入参数辨识模块 ====================
        from .battery_parameter_identifier import BatteryParameterIdentifier

        self.param_id = param_identifier if param_identifier else BatteryParameterIdentifier()

        # ==================== 基础电池参数 ====================
        self.C_nom = 4.0  # 额定容量 [Ah]
        self.SOC_init = 1.0  # 初始SOC

        # ==================== 设置默认参数曲线 ====================
        self._set_default_ocv_curve()  # 默认OCV-SOC曲线
        self._set_default_rc_params()  # 默认RC参数

        # ==================== 热模型参数 ====================
        self.m = 0.04  # 电池质量 [kg]
        self.C_heat = 900  # 比热容 [J/(kg·°C)]
        self.h = 15  # 对流换热系数 [W/(m²·°C)]
        self.A = 0.005  # 电池表面积 [m²]
        self.T_amb = 25  # 环境温度 [°C]
        self.T_init = 25  # 初始温度 [°C]

        # 温度系数
        self.dV_oc_dT = -0.0005  # OCV温度系数 [V/°C]
        self.Q_temp_coeff = 0.003  # 容量温度系数 [1/°C]

        # ==================== 老化模型参数 ====================
        self.alpha_c = 1e-8  # 循环老化系数 [Ah⁻¹]
        self.alpha_k = 1e-9  # 日历老化系数 [s⁻¹]
        self.Ea_aging = 50000  # 老化活化能 [J/mol]
        self.R_gas = 8.314  # 气体常数 [J/(mol·K)]
        self.lambda_soc = 0.5  # SOC应力系数
        self.beta = 0.5  # 内阻增长系数

        # ==================== 功耗参数 ====================
        self.P_base = 0.5  # 基础功耗 [W]
        self.P_screen_high = 2.0  # 高亮度屏幕功耗 [W]
        self.P_screen_low = 1.0  # 低亮度屏幕功耗 [W]
        self.P_cpu_high = 3.0  # 高CPU负载功耗 [W]
        self.P_cpu_low = 0.8  # 低CPU负载功耗 [W]
        self.P_gps = 0.5  # GPS功耗 [W]
        self.P_4g = 1.0  # 4G网络功耗 [W]
        self.P_wifi = 0.3  # Wi-Fi功耗 [W]

        # ==================== 状态变量初始化 ====================
        self.U1_init = 0.0  # 极化电压1初始值 [V]
        self.U2_init = 0.0  # 极化电压2初始值 [V]

    def _set_default_ocv_curve(self):
        """设置默认的OCV-SOC曲线 (典型NMC电池)"""
        soc_points = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
                               0.6, 0.7, 0.8, 0.9, 1.0])
        ocv_points = np.array([3.0, 3.4, 3.55, 3.65, 3.72, 3.78,
                               3.84, 3.90, 3.98, 4.08, 4.18])
        self.param_id.fit_ocv_soc_curve(soc_points, ocv_points)

    def _set_default_rc_params(self):
        """设置默认的RC参数曲线"""
        soc_points = np.array([0.0, 1.0])

        # 典型值设置 (基于论文数据)
        R0_default = 0.05
        R1_default = 0.015
        R2_default = 0.0015
        C1_default = 2400
        C2_default = 2400

        self.param_id.R0_soc_curve = interp1d(
            soc_points, [R0_default, R0_default],
            kind='linear', bounds_error=False,
            fill_value=(R0_default, R0_default)
        )
        self.param_id.R1_soc_curve = interp1d(
            soc_points, [R1_default, R1_default],
            kind='linear', bounds_error=False,
            fill_value=(R1_default, R1_default)
        )
        self.param_id.R2_soc_curve = interp1d(
            soc_points, [R2_default, R2_default],
            kind='linear', bounds_error=False,
            fill_value=(R2_default, R2_default)
        )
        self.param_id.C1_soc_curve = interp1d(
            soc_points, [C1_default, C1_default],
            kind='linear', bounds_error=False,
            fill_value=(C1_default, C1_default)
        )
        self.param_id.C2_soc_curve = interp1d(
            soc_points, [C2_default, C2_default],
            kind='linear', bounds_error=False,
            fill_value=(C2_default, C2_default)
        )

    def get_parameters_at_soc(self, soc):
        """
        功能: 获取当前SOC下的所有电池参数
        输入: soc - 当前SOC值 (0-1)
        输出: 参数字典
        """
        soc_clipped = np.clip(soc, 0.0, 1.0)

        return {
            'R0': float(self.param_id.R0_soc_curve(soc_clipped)),
            'R1': float(self.param_id.R1_soc_curve(soc_clipped)),
            'R2': float(self.param_id.R2_soc_curve(soc_clipped)),
            'C1': float(self.param_id.C1_soc_curve(soc_clipped)),
            'C2': float(self.param_id.C2_soc_curve(soc_clipped)),
            'OCV': float(self.param_id.ocv_soc_curve(soc_clipped))
        }

    def calculate_current(self, soc, U1, U2, T, P_total):
        """
        功能: 计算电池电流 (解决代数循环)
        方法: 求解 P_total = V_L * I，其中 V_L = OCV - I*R0 - U1 - U2
        输入: soc - 当前SOC
              U1, U2 - 极化电压
              T - 电池温度
              P_total - 总功耗
        输出: (电流I, 端电压V_L)
        """
        params = self.get_parameters_at_soc(soc)
        OCV = params['OCV']
        R0 = params['R0']

        # 考虑温度对R0的影响 (Arrhenius方程简化)
        T_k = T + 273.15
        R0_T = R0 * np.exp(30000 / self.R_gas * (1 / T_k - 1 / (25 + 273.15)))

        # 求解二次方程: P = (OCV - U1 - U2 - I*R0_T) * I
        a = R0_T
        b = -(OCV - U1 - U2)
        c = P_total

        discriminant = b ** 2 - 4 * a * c

        if discriminant >= 0:
            I1 = (-b - np.sqrt(discriminant)) / (2 * a)
            I2 = (-b + np.sqrt(discriminant)) / (2 * a)
            # 选择合理的正电流
            if I1 > 0 and I2 > 0:
                I = min(I1, I2)
            elif I1 > 0:
                I = I1
            elif I2 > 0:
                I = I2
            else:
                I = 0.1  # 默认小电流
        else:
            # 判别式为负，使用迭代法
            I = P_total / max(OCV - U1 - U2, 0.1)
            for _ in range(10):
                V_L = OCV - I * R0_T - U1 - U2
                if V_L > 0:
                    I_new = P_total / V_L
                    I = 0.7 * I + 0.3 * I_new  # 松弛迭代
                else:
                    break

        return max(I, 0), OCV - I * R0_T - U1 - U2

    def state_derivatives(self, t, state, P_total, T_amb):
        """
        功能: 计算状态方程导数 (模型核心)
        状态变量: [SOC, U1, U2, T, C_max]

        输入:
            t: 当前时间 (s)
            state: 状态向量 [SOC, U1, U2, T, C_max]
            P_total: 总功耗 (W)
            T_amb: 环境温度 (°C)

        输出: 状态导数向量
        """
        SOC, U1, U2, T, C_max = state

        # 获取当前SOC下的参数
        params = self.get_parameters_at_soc(SOC)
        R0 = params['R0']
        R1 = params['R1']
        R2 = params['R2']
        C1 = params['C1']
        C2 = params['C2']

        # 计算电流
        I, V_L = self.calculate_current(SOC, U1, U2, T, P_total)

        # 1. SOC变化率
        dSOC_dt = -I / (3600 * C_max) if C_max > 0 else 0

        # 2. 极化电压变化率 (二阶RC动力学)
        dU1_dt = -U1 / (R1 * C1) + I / C1
        dU2_dt = -U2 / (R2 * C2) + I / C2

        # 3. 温度变化率
        # 温度依赖的内阻
        T_k = T + 273.15
        R0_T = R0 * np.exp(30000 / self.R_gas * (1 / T_k - 1 / (25 + 273.15)))

        # 产热项: 焦耳热 + 反应热
        Q_gen = I ** 2 * R0_T + I * T * self.dV_oc_dT
        # 散热项: 牛顿冷却
        Q_diss = self.h * self.A * (T - T_amb)
        dT_dt = (Q_gen - Q_diss) / (self.m * self.C_heat)

        # 4. 容量衰减率 (老化模型)
        # 温度依赖的老化系数
        f_T = np.exp(-self.Ea_aging / (self.R_gas * T_k))
        # SOC应力函数
        g_SOC = np.exp(self.lambda_soc * SOC)

        # 总老化率
        aging_rate = (self.alpha_c * abs(I) ** 1.5 +
                      self.alpha_k * f_T * g_SOC)
        dC_max_dt = -aging_rate * C_max

        return [dSOC_dt, dU1_dt, dU2_dt, dT_dt, dC_max_dt]

    def simulate_scenario(self, scenario_name, duration_hours=10, dt_minutes=1):
        """
        功能: 模拟特定使用场景下的电池行为

        输入:
            scenario_name: 场景名称 ("待机", "视频播放", "导航", "大型游戏")
            duration_hours: 模拟时长 (小时)
            dt_minutes: 时间步长 (分钟)

        输出: 包含所有模拟结果的字典
        """
        # 场景功耗设置
        scenario_configs = {
            "待机": {
                "P_total": self.P_base,
                "T_amb": 25
            },
            "视频播放": {
                "P_total": self.P_base + self.P_screen_low + self.P_cpu_low + self.P_wifi,
                "T_amb": 25
            },
            "导航": {
                "P_total": self.P_base + self.P_screen_high + self.P_cpu_high +
                           self.P_gps + self.P_4g,
                "T_amb": 30
            },
            "大型游戏": {
                "P_total": self.P_base + self.P_screen_high + self.P_cpu_high + self.P_wifi,
                "T_amb": 28
            }
        }

        if scenario_name not in scenario_configs:
            raise ValueError(f"未知场景: {scenario_name}")

        config = scenario_configs[scenario_name]
        P_total = config["P_total"]
        T_amb = config["T_amb"]

        # 初始状态
        initial_state = [
            self.SOC_init,
            self.U1_init,
            self.U2_init,
            self.T_init,
            self.C_nom
        ]

        # 时间设置
        t_span = (0, duration_hours * 3600)  # 转换为秒
        dt_seconds = dt_minutes * 60
        t_eval = np.arange(0, t_span[1] + dt_seconds, dt_seconds)

        # 求解ODE
        def deriv_func(t, y):
            return self.state_derivatives(t, y, P_total, T_amb)

        try:
            solution = solve_ivp(
                deriv_func, t_span, initial_state,
                t_eval=t_eval, method='RK45',
                rtol=1e-6, atol=1e-9
            )
        except Exception as e:
            print(f"求解ODE时出错 ({scenario_name}): {e}")
            return None

        # 提取结果
        t_hours = solution.t / 3600
        SOC_result = solution.y[0]
        U1_result = solution.y[1]
        U2_result = solution.y[2]
        T_result = solution.y[3]
        C_max_result = solution.y[4]

        # 计算端电压和电流
        V_L_result = []
        I_result = []
        for i in range(len(t_hours)):
            I, V_L = self.calculate_current(
                SOC_result[i], U1_result[i], U2_result[i],
                T_result[i], P_total
            )
            I_result.append(I)
            V_L_result.append(V_L)

        # 计算电池健康状态
        SOH_result = C_max_result / self.C_nom * 100

        # 返回结果字典
        return {
            't': t_hours,
            'SOC': SOC_result,
            'V_L': np.array(V_L_result),
            'I': np.array(I_result),
            'T': T_result,
            'C_max': C_max_result,
            'SOH': SOH_result,
            'U1': U1_result,
            'U2': U2_result,
            'P_total': P_total,
            'T_amb': T_amb,
            'scenario': scenario_name
        }

    def find_time_to_empty(self, results, threshold_SOC=0.05):
        """
        功能: 计算电池耗尽时间 (到达阈值SOC的时间)
        输入: results - 模拟结果字典
              threshold_SOC - 阈值SOC (默认5%)
        输出: 耗尽时间 (小时)，若未耗尽则返回inf
        """
        SOC_array = results['SOC']
        t_array = results['t']

        # 找到SOC首次低于阈值的时间
        below_threshold = np.where(SOC_array <= threshold_SOC)[0]

        if len(below_threshold) > 0:
            return t_array[below_threshold[0]]
        else:
            # 线性外推估计
            if len(SOC_array) >= 2:
                last_idx = -1
                slope = (SOC_array[last_idx] - SOC_array[last_idx - 1]) / \
                        (t_array[last_idx] - t_array[last_idx - 1])

                if slope < -1e-6:  # SOC在下降
                    tte = t_array[last_idx] + \
                          (threshold_SOC - SOC_array[last_idx]) / slope
                    return min(tte, t_array[-1] * 1.5)

        return np.inf  # 未耗尽