"""
智能手机电池连续时间模型 - 主程序模块
功能: 执行完整的电池建模与分析流程
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# 打印调试信息（可选）
print(f"项目根目录: {PROJECT_ROOT}")
print(f"Python路径: {sys.path[:2]}")  # 只打印前两个路径

# ==================== 导入模块 ====================
try:
    from smartphone_battery_model import (
        BatteryParameterIdentifier,
        SmartphoneBatteryModel,
        SensitivityAnalyzer,
        VisualizationTools
    )
    print("导入成功！")
except ImportError as e:
    print(f"导入失败: {e}")
    print("检查以下内容:")
    print(f"1. 确保在目录 {PROJECT_ROOT} 中有 smartphone_battery_model 目录")
    print("2. 确保 smartphone_battery_model 目录中有 __init__.py 文件")
    print("3. 确保 __init__.py 文件中正确导出了所有类")
    sys.exit(1)

# ==================== 主程序代码从这里开始 ====================
def run_battery_simulation():
    """运行电池仿真"""
    print("="*70)
    print("智能手机电池连续时间模型 - 二阶RC等效电路")
    print("="*70)

    # 1. 初始化电池模型
    print("\n1. 初始化电池模型...")
    battery_model = SmartphoneBatteryModel()

    # 2. 运行多场景分析
    print("\n2. 运行多场景仿真分析...")
    scenarios_to_simulate = ["待机", "视频播放", "导航", "大型游戏"]

    results_dict = {}
    for scenario in scenarios_to_simulate:
        print(f"  模拟场景: {scenario}...")
        results = battery_model.simulate_scenario(scenario, duration_hours=10)
        if results is not None:
            results_dict[scenario] = results
            tte = battery_model.find_time_to_empty(results)
            if tte < np.inf:
                print(f"    预测耗尽时间: {tte:.2f} 小时")
            else:
                print(f"    预测耗尽时间: > 10 小时 (未耗尽)")

    # 3. 可视化结果
    print("\n3. 生成可视化图表...")
    VisualizationTools.plot_comparison_results(results_dict)

    return battery_model, results_dict


def run_sensitivity_analysis(battery_model=None):
    """运行敏感性分析"""
    print("\n" + "="*70)
    print("运行参数敏感性分析")
    print("="*70)

    if battery_model is None:
        print("初始化电池模型...")
        battery_model = SmartphoneBatteryModel()

    # 初始化敏感性分析器
    analyzer = SensitivityAnalyzer(battery_model)

    # 运行全面的敏感性分析
    print("正在进行系统仿真计算，请稍候...")
    analysis_results = analyzer.run_comprehensive_sensitivity_analysis(
        scenario="视频播放"
    )

    # 绘制敏感性分析图表
    VisualizationTools.plot_sensitivity_analysis(analysis_results)

    # 参数敏感性排序
    elasticities = analyzer.rank_parameter_sensitivity(analysis_results)

    return analysis_results, elasticities


def main():
    """主函数"""
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    print("智能手机电池建模与分析系统")
    print("="*70)

    # 运行电池仿真
    battery_model, results_dict = run_battery_simulation()

    # 运行敏感性分析
    analysis_results, elasticities = run_sensitivity_analysis(battery_model)

    print("\n" + "="*70)
    print("分析完成！")
    print("="*70)

    return battery_model, results_dict, analysis_results, elasticities


if __name__ == "__main__":
    # 运行完整的主程序
    battery_model, results_dict, analysis_results, elasticities = main()

    # 示例：单独运行某个功能
    # custom_model = SmartphoneBatteryModel()
    # results = custom_model.simulate_scenario("导航", duration_hours=8)
    # tte = custom_model.find_time_to_empty(results)
    # print(f"导航场景耗尽时间: {tte:.2f}小时")