#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验5：M₂(F₂) 的 Frobenius 映射轨道分解

任务：
1. 遍历 M₂(F₂) 的16个矩阵
2. 追踪每个矩阵在 φ: X → X² 迭代下的轨迹
3. 分类统计：不动点、周期轨道、收敛到零
4. 输出轨道分解的拓扑结构
"""

import numpy as np
from collections import defaultdict


def generate_all_matrices():
    """生成 M₂(F₂) 的所有16个矩阵"""
    matrices = []
    for i in range(16):
        # 将整数转换为2×2矩阵
        a = (i >> 3) & 1
        b = (i >> 2) & 1
        c = (i >> 1) & 1
        d = i & 1
        matrices.append(np.array([[a, b], [c, d]], dtype=int))
    return matrices


def matrix_square(A):
    """计算矩阵在 F₂ 上的平方"""
    return np.dot(A, A) % 2


def matrix_to_int(A):
    """将矩阵转换为整数表示（用于标识）"""
    return A[0][0] * 8 + A[0][1] * 4 + A[1][0] * 2 + A[1][1]


def matrix_to_str(A):
    """将矩阵转换为字符串表示"""
    return f"[{A[0][0]} {A[0][1]}; {A[1][0]} {A[1][1]}]"


def find_orbit(A, max_iterations=20):
    """
    追踪矩阵A在φ迭代下的轨道
    
    返回：
        orbit: 轨道序列
        orbit_type: 轨道类型 ('fixed', 'periodic', 'nilpotent')
        period: 周期长度
        preperiod: 预周期长度（进入循环前的步数）
    """
    zero_matrix = np.array([[0, 0], [0, 0]], dtype=int)
    
    # 特殊情况：零矩阵本身
    if np.array_equal(A, zero_matrix):
        return [A.copy()], 'fixed', 1, 0
    
    orbit = [A.copy()]
    current = A.copy()
    
    for i in range(max_iterations):
        next_matrix = matrix_square(current)
        
        # 检查是否到达零矩阵
        if np.array_equal(next_matrix, zero_matrix):
            orbit.append(next_matrix.copy())
            return orbit, 'nilpotent', 0, len(orbit) - 1
        
        # 检查是否回到之前的状态
        for j, prev in enumerate(orbit):
            if np.array_equal(next_matrix, prev):
                # 找到循环
                if j == len(orbit) - 1:
                    # 不动点
                    return orbit, 'fixed', 1, 0
                else:
                    # 周期轨道
                    period = len(orbit) - j
                    preperiod = j
                    return orbit, 'periodic', period, preperiod
        
        orbit.append(next_matrix.copy())
        current = next_matrix
    
    return orbit, 'unknown', 0, 0


def main():
    """主函数"""
    
    print("=" * 80)
    print("实验5：M₂(F₂) 的 Frobenius 映射轨道分解")
    print("=" * 80)
    print()
    
    # 生成所有矩阵
    all_matrices = generate_all_matrices()
    print(f"M₂(F₂) 包含 {len(all_matrices)} 个矩阵")
    print()
    
    # 追踪所有轨道
    orbits = []
    fixed_points = []
    periodic_orbits = []
    nilpotent_matrices = []
    
    print("1. 追踪所有矩阵的轨道")
    print("-" * 80)
    
    for i, A in enumerate(all_matrices):
        orbit, orbit_type, period, preperiod = find_orbit(A)
        
        orbit_info = {
            'start_matrix': A,
            'start_int': matrix_to_int(A),
            'orbit': orbit,
            'type': orbit_type,
            'period': period,
            'preperiod': preperiod
        }
        orbits.append(orbit_info)
        
        if orbit_type == 'fixed':
            fixed_points.append(orbit_info)
        elif orbit_type == 'periodic':
            periodic_orbits.append(orbit_info)
        elif orbit_type == 'nilpotent':
            nilpotent_matrices.append(orbit_info)
    
    # 统计
    print("\n2. 分类统计")
    print("-" * 80)
    
    print(f"\n总矩阵数：{len(all_matrices)}")
    print(f"\n【不动点】（A² = A，幂等矩阵）：{len(fixed_points)} 个")
    for fp in fixed_points:
        A = fp['start_matrix']
        print(f"  {matrix_to_str(A)} (编号 {fp['start_int']})")
    
    print(f"\n【周期轨道】：{len(periodic_orbits)} 个矩阵")
    # 去重周期轨道
    seen_cycles = set()
    unique_cycles = []
    for po in periodic_orbits:
        cycle_key = tuple(matrix_to_int(m) for m in po['orbit'][po['preperiod']:])
        if cycle_key not in seen_cycles:
            seen_cycles.add(cycle_key)
            unique_cycles.append(po)
    
    for uc in unique_cycles:
        cycle = uc['orbit'][uc['preperiod']:]
        cycle_str = " → ".join([matrix_to_str(m) for m in cycle])
        print(f"  周期 {uc['period']}：{cycle_str}")
    
    print(f"\n【幂零矩阵】（收敛到零）：{len(nilpotent_matrices)} 个")
    for nm in nilpotent_matrices:
        A = nm['start_matrix']
        print(f"  {matrix_to_str(A)} (编号 {nm['start_int']})，{nm['preperiod']} 步收敛到零")
    
    # 轨道分解图
    print("\n3. 轨道分解的拓扑结构")
    print("-" * 80)
    
    print("\n邻接表表示：")
    for i, orbit_info in enumerate(orbits):
        A = orbit_info['start_matrix']
        next_A = matrix_square(A)
        print(f"  {matrix_to_int(A):2d} {matrix_to_str(A):20s} → {matrix_to_int(next_A):2d} {matrix_to_str(next_A)}")
    
    # 总结
    print("\n" + "=" * 80)
    print("实验5总结")
    print("=" * 80)
    print(f"\nM₂(F₂) 的 Frobenius 映射 φ: X → X² 的轨道分解：")
    print(f"  • 不动点（幂等矩阵）：{len(fixed_points)} 个")
    print(f"  • 周期轨道矩阵：{len(periodic_orbits)} 个（{len(unique_cycles)} 个独立周期）")
    print(f"  • 幂零矩阵：{len(nilpotent_matrices)} 个")
    print(f"  • 总计：{len(fixed_points) + len(periodic_orbits) + len(nilpotent_matrices)} 个矩阵")
    print()


if __name__ == "__main__":
    main()
