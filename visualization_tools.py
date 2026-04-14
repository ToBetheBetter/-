"""
模块4: 可视化与工具模块
功能: 生成各种分析图表
"""

import matplotlib.pyplot as plt
import numpy as np


class VisualizationTools:
    """
    可视化工具模块
    功能: 生成各种分析图表

    主要方法:
    1. plot_comparison_results() - 绘制多场景对比图表
    2. plot_sensitivity_analysis() - 绘制敏感性分析图表
    3. plot_voltage_response() - 绘制电压响应曲线
    """

    @staticmethod
    def plot_comparison_results(results_dict):
        """
        功能: 绘制多场景对比结果

        输入: results_dict - 场景名到结果字典的映射
        输出: 显示9个子图的综合图表
        """
        if not results_dict:
            print("没有有效结果可绘制")
            return

        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle('智能手机电池模型 - 多场景仿真对比', fontsize=16)

        scenarios = list(results_dict.keys())
        colors = plt.cm.Set1(np.linspace(0, 1, len(scenarios)))

        # 1. SOC vs 时间
        ax = axes[0, 0]
        for idx, scenario in enumerate(scenarios):
            results = results_dict[scenario]
            ax.plot(results['t'], results['SOC']*100,
                   label=scenario, color=colors[idx], linewidth=2)
        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel('SOC (%)')
        ax.set_ylim(0, 105)
        ax.axhline(y=5, color='r', linestyle='--', alpha=0.5, label='关机阈值 (5%)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_title('荷电状态变化')

        # 2. 温度 vs 时间
        ax = axes[0, 1]
        for idx, scenario in enumerate(scenarios):
            results = results_dict[scenario]
            ax.plot(results['t'], results['T'],
                   label=scenario, color=colors[idx], linewidth=2)
        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel('温度 (°C)')
        ax.axhline(y=35, color='r', linestyle='--', alpha=0.5, label='高温阈值')
        ax.axhline(y=45, color='darkred', linestyle='--', alpha=0.5, label='危险阈值')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_title('电池温度')

        # 3. 端电压 vs 时间
        ax = axes[0, 2]
        for idx, scenario in enumerate(scenarios):
            results = results_dict[scenario]
            ax.plot(results['t'], results['V_L'],
                   label=scenario, color=colors[idx], linewidth=2)
        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel('端电压 (V)')
        ax.axhline(y=3.4, color='r', linestyle='--', alpha=0.5, label='关机电压')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_title('电池端电压')

        # 4. 电流 vs 时间
        ax = axes[1, 0]
        for idx, scenario in enumerate(scenarios):
            results = results_dict[scenario]
            ax.plot(results['t'], results['I'],
                   label=scenario, color=colors[idx], linewidth=2)
        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel('电流 (A)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_title('放电电流')

        # 5. 健康状态 vs 时间
        ax = axes[1, 1]
        for idx, scenario in enumerate(scenarios):
            results = results_dict[scenario]
            ax.plot(results['t'], results['SOH'],
                   label=scenario, color=colors[idx], linewidth=2)
        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel('SOH (%)')
        ax.set_ylim(99.9, 100.1)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_title('电池健康状态 (短期老化)')

        # 6. 极化电压1 vs 时间
        ax = axes[1, 2]
        for idx, scenario in enumerate(scenarios):
            results = results_dict[scenario]
            ax.plot(results['t'], results['U1'],
                   label=scenario, color=colors[idx], linewidth=1.5, alpha=0.7)
        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel('极化电压 U1 (V)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_title('快动态极化电压')

        # 7. 极化电压2 vs 时间
        ax = axes[2, 0]
        for idx, scenario in enumerate(scenarios):
            results = results_dict[scenario]
            ax.plot(results['t'], results['U2'],
                   label=scenario, color=colors[idx], linewidth=1.5, alpha=0.7)
        ax.set_xlabel('时间 (小时)')
        ax.set_ylabel('极化电压 U2 (V)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_title('慢动态极化电压')

        # 8. 功耗分析
        ax = axes[2, 1]
        scenario_names = []
        power_values = []
        for scenario in scenarios:
            results = results_dict[scenario]
            scenario_names.append(scenario)
            power_values.append(results['P_total'])

        bars = ax.bar(scenario_names, power_values, color=colors[:len(scenarios)])
        ax.set_xlabel('使用场景')
        ax.set_ylabel('总功耗 (W)')
        ax.set_title('各场景功耗对比')
        ax.grid(True, alpha=0.3, axis='y')

        # 在柱状图上显示数值
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}W', ha='center', va='bottom')

        # 9. 耗尽时间对比
        ax = axes[2, 2]
        tte_values = []
        valid_scenarios = []
        for scenario in scenarios:
            results = results_dict[scenario]
            # 使用简单方法计算TTE
            soc_array = results['SOC']
            t_array = results['t']
            below_threshold = np.where(soc_array <= 0.05)[0]
            if len(below_threshold) > 0:
                tte = t_array[below_threshold[0]]
                tte_values.append(tte)
                valid_scenarios.append(scenario)

        if valid_scenarios:
            tte_colors = [colors[scenarios.index(s)] for s in valid_scenarios]
            bars_tte = ax.bar(valid_scenarios, tte_values, color=tte_colors)
            ax.set_xlabel('使用场景')
            ax.set_ylabel('耗尽时间 (小时)')
            ax.set_title('电池耗尽时间预测')
            ax.grid(True, alpha=0.3, axis='y')

            for bar in bars_tte:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}h', ha='center', va='bottom')

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_sensitivity_analysis(analysis_results):
        """
        功能: 绘制敏感性分析结果

        输入: analysis_results - 敏感性分析结果字典
        输出: 显示6个参数的敏感性图表
        """
        if not analysis_results:
            print("没有分析结果可绘制")
            return

        n_params = len(analysis_results)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('参数敏感性分析 - 对电池耗尽时间的影响', fontsize=16)

        axes_flat = axes.flatten()
        param_keys = list(analysis_results.keys())

        for idx, param_key in enumerate(param_keys[:6]):  # 最多显示6个参数
            if idx >= len(axes_flat):
                break

            ax = axes_flat[idx]
            result = analysis_results[param_key]

            # 准备数据
            values = result['values']
            tte_changes = result['tte_change_percent']

            # 绘制柱状图或折线图
            if param_key == 'network':
                # 网络模式用柱状图
                labels = ['Wi-Fi', '4G', '5G']
                bars = ax.bar(range(len(values)), tte_changes, color=['green', 'blue', 'red'])
                ax.set_xticks(range(len(values)))
                ax.set_xticklabels(labels)
                ax.set_xlabel('网络模式')
            else:
                # 其他参数用折线图
                ax.plot(values, tte_changes, 'o-', linewidth=2, markersize=8)
                ax.set_xlabel(param_key)

            ax.set_ylabel('续航变化率 (%)')
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.grid(True, alpha=0.3)

            # 设置标题
            titles = {
                'brightness': '屏幕亮度',
                'temperature': '环境温度',
                'cpu_load': 'CPU负载',
                'network': '网络模式',
                'health': '电池健康度',
                'cooling': '散热条件'
            }
            ax.set_title(titles.get(param_key, param_key))

        # 隐藏多余的子图
        for idx in range(len(param_keys), len(axes_flat)):
            axes_flat[idx].axis('off')

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_voltage_response(time_data, voltage_data, current_data, title="电压响应曲线"):
        """
        功能: 绘制电压响应曲线

        输入: time_data - 时间数据
              voltage_data - 电压数据
              current_data - 电流数据
              title - 图表标题
        输出: 显示电压和电流的图表
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # 电压曲线
        ax1.plot(time_data, voltage_data, 'b-', linewidth=2, label='端电压')
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('电压 (V)', color='b')
        ax1.tick_params(axis='y', labelcolor='b')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper left')

        # 电流曲线
        ax2.plot(time_data, current_data, 'r-', linewidth=2, label='电流')
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('电流 (A)', color='r')
        ax2.tick_params(axis='y', labelcolor='r')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='upper left')

        plt.suptitle(title)
        plt.tight_layout()
        plt.show()