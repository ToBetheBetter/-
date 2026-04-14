"""
模块3: 敏感性分析模块 (SensitivityAnalyzer)
功能: 定量评估模型输入参数对输出（如耗尽时间）的影响
"""

import numpy as np


class SensitivityAnalyzer:
    """
    参数敏感性分析模块
    功能: 定量评估模型输入参数对输出（如耗尽时间）的影响

    主要方法:
    1. analyze_parameter_sensitivity() - 分析单个参数敏感性
    2. run_comprehensive_sensitivity_analysis() - 运行全面分析
    3. calculate_elasticity() - 计算弹性系数
    4. rank_parameter_sensitivity() - 参数敏感性排序
    """

    def __init__(self, battery_model):
        self.model = battery_model
        self.base_scenario = "视频播放"  # 基准场景
        self.results_cache = {}  # 缓存结果以提高效率

    def analyze_parameter_sensitivity(self, param_name, param_range,
                                      scenario=None, duration_hours=8):
        """
        功能: 分析单个参数对耗尽时间的敏感性

        输入:
            param_name: 参数名 ('screen_brightness_factor', 'ambient_temperature'等)
            param_range: 参数变化范围数组
            scenario: 使用场景，默认为基准场景
            duration_hours: 模拟时长

        输出: 包含参数值、耗尽时间、变化率等数据的字典
        """
        if scenario is None:
            scenario = self.base_scenario

        results = {
            'parameter': param_name,
            'scenario': scenario,
            'values': [],
            'tte': [],
            'tte_change_percent': [],
            'base_tte': None
        }

        # 首先获取基准情况（参数=1.0或原始值）
        base_tte = self._simulate_with_parameter(param_name, 1.0, scenario, duration_hours)
        results['base_tte'] = base_tte

        # 遍历参数范围
        for value in param_range:
            tte = self._simulate_with_parameter(param_name, value, scenario, duration_hours)

            results['values'].append(value)
            results['tte'].append(tte)

            # 计算相对于基准的变化率
            if base_tte > 0 and tte < np.inf:
                change_pct = (tte - base_tte) / base_tte * 100
            else:
                change_pct = 0
            results['tte_change_percent'].append(change_pct)

        return results

    def _simulate_with_parameter(self, param_name, param_value, scenario, duration_hours):
        """
        功能: 根据参数调整运行仿真
        输入: param_name - 参数名
              param_value - 参数值
              scenario - 使用场景
              duration_hours - 模拟时长
        输出: 耗尽时间 (小时)
        """
        cache_key = f"{param_name}_{param_value}_{scenario}"

        if cache_key in self.results_cache:
            return self.results_cache[cache_key]

        # 根据参数名调整模型
        original_value = self._adjust_model_parameter(param_name, param_value)

        # 运行仿真
        results = self.model.simulate_scenario(scenario, duration_hours)

        if results is not None:
            tte = self.model.find_time_to_empty(results)
        else:
            tte = np.inf

        # 恢复原始参数值
        self._restore_model_parameter(param_name, original_value)

        # 缓存结果
        self.results_cache[cache_key] = tte

        return tte

    def _adjust_model_parameter(self, param_name, param_value):
        """
        功能: 根据参数名调整模型中的对应参数
        输入: param_name - 参数名
              param_value - 参数值
        输出: 原始参数值 (用于恢复)
        """
        original_value = None

        if param_name == 'screen_brightness_factor':
            # 屏幕亮度因子：1.0为基准亮度
            original_value = {
                'high': self.model.P_screen_high,
                'low': self.model.P_screen_low
            }
            # 假设屏幕功耗与亮度因子成平方关系（OLED特性）
            brightness_factor = param_value
            self.model.P_screen_high = 2.0 * (brightness_factor ** 2.2)
            self.model.P_screen_low = 1.0 * (brightness_factor ** 2.2)

        elif param_name == 'ambient_temperature':
            # 环境温度直接调整
            original_value = self.model.T_amb
            self.model.T_amb = param_value

        elif param_name == 'cpu_load_factor':
            # CPU负载因子：1.0为基准负载
            original_value = {
                'high': self.model.P_cpu_high,
                'low': self.model.P_cpu_low
            }
            # 假设CPU功耗与负载因子成立方关系（DVFS特性）
            load_factor = param_value
            self.model.P_cpu_high = 3.0 * (load_factor ** 3)
            self.model.P_cpu_low = 0.8 * load_factor  # 低负载时线性关系

        elif param_name == 'network_mode':
            # 网络模式：用数值表示不同模式
            original_value = self.model.P_4g  # 保存4G功耗作为基准
            if param_value == 1:  # Wi-Fi
                self.model.P_4g = 0.3  # 实际上使用Wi-Fi功耗
            elif param_value == 2:  # 4G
                self.model.P_4g = 1.0  # 基准4G功耗
            elif param_value == 3:  # 5G
                self.model.P_4g = 1.8  # 5G更高功耗

        elif param_name == 'battery_health':
            # 电池健康度：容量衰减因子
            original_value = self.model.C_nom
            self.model.C_nom = 4.0 * param_value  # param_value=0.8表示80%健康度

        elif param_name == 'thermal_resistance':
            # 散热系数：h值，模拟不同散热条件
            original_value = self.model.h
            self.model.h = param_value

        else:
            raise ValueError(f"未知参数: {param_name}")

        return original_value

    def _restore_model_parameter(self, param_name, original_value):
        """
        功能: 恢复模型的原始参数
        输入: param_name - 参数名
              original_value - 原始参数值
        """
        if param_name == 'screen_brightness_factor':
            self.model.P_screen_high = original_value['high']
            self.model.P_screen_low = original_value['low']

        elif param_name == 'ambient_temperature':
            self.model.T_amb = original_value

        elif param_name == 'cpu_load_factor':
            self.model.P_cpu_high = original_value['high']
            self.model.P_cpu_low = original_value['low']

        elif param_name == 'network_mode':
            self.model.P_4g = original_value

        elif param_name == 'battery_health':
            self.model.C_nom = original_value

        elif param_name == 'thermal_resistance':
            self.model.h = original_value

    def run_comprehensive_sensitivity_analysis(self, scenario="视频播放"):
        """
        功能: 运行全面的参数敏感性分析

        输入: scenario - 基准场景
        输出: 包含所有参数分析结果的字典
        """
        print("="*70)
        print("参数敏感性分析 - 基于模型仿真计算")
        print("="*70)

        analysis_results = {}

        # 1. 屏幕亮度敏感性
        print("\n1. 屏幕亮度对续航的影响:")
        brightness_range = [0.3, 0.5, 0.7, 1.0, 1.2, 1.5]  # 亮度因子
        brightness_result = self.analyze_parameter_sensitivity(
            'screen_brightness_factor', brightness_range, scenario
        )
        analysis_results['brightness'] = brightness_result
        self._print_sensitivity_result(brightness_result, "亮度因子")

        # 2. 环境温度敏感性
        print("\n2. 环境温度对续航的影响:")
        temperature_range = [15, 20, 25, 30, 35, 40]  # 摄氏度
        temp_result = self.analyze_parameter_sensitivity(
            'ambient_temperature', temperature_range, scenario
        )
        analysis_results['temperature'] = temp_result
        self._print_sensitivity_result(temp_result, "环境温度(°C)")

        # 3. CPU负载敏感性
        print("\n3. CPU负载对续航的影响:")
        cpu_range = [0.2, 0.5, 0.8, 1.0, 1.2, 1.5]  # 负载因子
        cpu_result = self.analyze_parameter_sensitivity(
            'cpu_load_factor', cpu_range, scenario
        )
        analysis_results['cpu_load'] = cpu_result
        self._print_sensitivity_result(cpu_result, "CPU负载因子")

        # 4. 网络模式敏感性
        print("\n4. 网络模式对续航的影响:")
        network_range = [1, 2, 3]  # 1:Wi-Fi, 2:4G, 3:5G
        network_result = self.analyze_parameter_sensitivity(
            'network_mode', network_range, scenario
        )
        analysis_results['network'] = network_result
        # 自定义打印网络模式结果
        network_labels = {1: "Wi-Fi", 2: "4G", 3: "5G"}
        print(f"  基准场景: {scenario}")
        print(f"  基准续航: {network_result['base_tte']:.2f}小时")
        for i, mode in enumerate(network_range):
            print(f"  {network_labels[mode]}: {network_result['tte'][i]:.2f}小时, "
                  f"变化: {network_result['tte_change_percent'][i]:+.1f}%")

        # 5. 电池健康度敏感性
        print("\n5. 电池健康度对续航的影响:")
        health_range = [0.6, 0.7, 0.8, 0.9, 1.0]  # 健康度因子
        health_result = self.analyze_parameter_sensitivity(
            'battery_health', health_range, scenario
        )
        analysis_results['health'] = health_result
        self._print_sensitivity_result(health_result, "电池健康度")

        # 6. 散热条件敏感性
        print("\n6. 散热条件对续航的影响:")
        cooling_range = [5, 10, 15, 20, 25]  # 换热系数h [W/(m²·°C)]
        cooling_result = self.analyze_parameter_sensitivity(
            'thermal_resistance', cooling_range, scenario
        )
        analysis_results['cooling'] = cooling_result
        self._print_sensitivity_result(cooling_result, "换热系数")

        return analysis_results

    def _print_sensitivity_result(self, result, param_label):
        """
        功能: 打印敏感性分析结果
        输入: result - 分析结果字典
              param_label - 参数标签
        """
        print(f"  基准场景: {result['scenario']}")
        print(f"  基准续航: {result['base_tte']:.2f}小时")

        for i, value in enumerate(result['values']):
            tte = result['tte'][i]
            change = result['tte_change_percent'][i]

            if tte < np.inf:
                print(f"  {param_label}={value}: {tte:.2f}小时, 变化: {change:+.1f}%")
            else:
                print(f"  {param_label}={value}: 未耗尽 (>{result['base_tte']*1.5:.1f}小时)")

    def calculate_elasticity(self, result):
        """
        功能: 计算参数弹性系数
        方法: 弹性系数 = 续航变化百分比 / 参数变化百分比
        输入: result - 敏感性分析结果
        输出: 弹性系数 (负值表示参数增加导致续航减少)
        """
        if len(result['values']) < 2:
            return 0

        # 找到最接近基准值1.0的参数点
        base_idx = min(range(len(result['values'])),
                      key=lambda i: abs(result['values'][i] - 1.0))

        if base_idx == 0 or base_idx == len(result['values']) - 1:
            # 基准值在端点，使用相邻点
            if base_idx == 0:
                param_change = (result['values'][1] - result['values'][0]) / result['values'][0]
                tte_change = result['tte_change_percent'][1] / 100
            else:
                param_change = (result['values'][-1] - result['values'][-2]) / result['values'][-2]
                tte_change = result['tte_change_percent'][-1] / 100
        else:
            # 使用前后两点的平均变化
            param_change_forward = (result['values'][base_idx+1] - result['values'][base_idx]) / result['values'][base_idx]
            param_change_backward = (result['values'][base_idx] - result['values'][base_idx-1]) / result['values'][base_idx-1]
            param_change = (param_change_forward + abs(param_change_backward)) / 2

            tte_change_forward = result['tte_change_percent'][base_idx+1] / 100
            tte_change_backward = result['tte_change_percent'][base_idx-1] / 100
            tte_change = (tte_change_forward + tte_change_backward) / 2

        if abs(param_change) > 1e-6:
            elasticity = tte_change / param_change
        else:
            elasticity = 0

        return elasticity

    def rank_parameter_sensitivity(self, analysis_results):
        """
        功能: 根据弹性系数对参数敏感性进行排序

        输入: analysis_results - 包含所有参数分析结果的字典
        输出: 弹性系数字典
        """
        print("\n" + "="*70)
        print("参数敏感性排序（弹性系数：续航变化%/参数变化%）")
        print("="*70)

        elasticities = {}
        for param_key, result in analysis_results.items():
            elasticity = self.calculate_elasticity(result)
            elasticities[param_key] = elasticity

        # 按弹性绝对值排序（越负越敏感）
        sorted_params = sorted(elasticities.items(), key=lambda x: x[1])

        param_names = {
            'brightness': '屏幕亮度',
            'temperature': '环境温度',
            'cpu_load': 'CPU负载',
            'network': '网络模式',
            'health': '电池健康度',
            'cooling': '散热条件'
        }

        print(f"\n{'排名':<5} {'参数':<12} {'弹性系数':<12} {'敏感性':<15}")
        print("-"*50)

        for rank, (param_key, elasticity) in enumerate(sorted_params, 1):
            param_name = param_names.get(param_key, param_key)

            # 根据弹性系数判断敏感性级别
            if elasticity < -1.5:
                sensitivity = "极高"
            elif elasticity < -1.0:
                sensitivity = "高"
            elif elasticity < -0.5:
                sensitivity = "中等"
            elif elasticity < -0.2:
                sensitivity = "低"
            else:
                sensitivity = "极低"

            print(f"{rank:<5} {param_name:<12} {elasticity:<12.3f} {sensitivity:<15}")

        print("\n解读：")
        print("• 弹性系数<-1：参数变化1%导致续航变化超过1%（高敏感性）")
        print("• -1<弹性系数<-0.5：中等敏感性")
        print("• 弹性系数>-0.5：低敏感性")

        return elasticities