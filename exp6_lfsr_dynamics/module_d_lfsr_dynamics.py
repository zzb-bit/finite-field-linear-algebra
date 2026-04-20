#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验6修正：5级LFSR状态转移全记录

修正内容：
1. 使用通用算法搜索 Fₚ 上的5次本原多项式（而非硬编码）
2. 修正 LFSR 反馈逻辑，正确处理所有反馈系数
3. 支持 F₂、F₃、F₅ 三个域

本原多项式的判定条件：
  f(x) = x^5 + c₄x^4 + c₃x^3 + c₂x^2 + c₁x + c₀ ∈ Fₚ[x]
  f(x) 是本原多项式 ⟺ x 在 Fₚ[x]/(f(x)) 中的乘法阶为 p⁵-1
"""

from math import gcd
from functools import reduce


def poly_mod(coeffs, modulus_coeffs, p):
    """
    多项式取模运算
    
    coeffs: 被除式系数列表 [a₀, a₁, ..., aₙ]（低次到高次）
    modulus_coeffs: 模式系数列表 [m₀, m₁, ..., mₖ]（低次到高次）
    p: 特征
    
    返回余式系数（低次到高次）
    """
    coeffs = list(coeffs)
    mod_deg = len(modulus_coeffs) - 1
    
    while len(coeffs) - 1 >= mod_deg and len(coeffs) > 0:
        # 找最高次项
        while len(coeffs) > 0 and coeffs[-1] % p == 0:
            coeffs.pop()
        if len(coeffs) - 1 < mod_deg or len(coeffs) == 0:
            break
        
        # 计算商的最高次项系数
        lead = coeffs[-1] * pow(modulus_coeffs[-1], -1, p) % p
        deg_diff = len(coeffs) - 1 - mod_deg
        
        # 减去 lead * x^deg_diff * modulus
        for i in range(len(modulus_coeffs)):
            idx = i + deg_diff
            if idx < len(coeffs):
                coeffs[idx] = (coeffs[idx] - lead * modulus_coeffs[i]) % p
        
        # 清理高次零项
        while len(coeffs) > 0 and coeffs[-1] % p == 0:
            coeffs.pop()
    
    return coeffs if coeffs else [0]


def poly_pow_mod(base_coeffs, exp, modulus_coeffs, p):
    """
    快速幂：计算 base^exp mod modulus in Fₚ[x]
    
    base_coeffs, modulus_coeffs: 低次到高次
    """
    # 初始化为 1
    result = [1]
    base = poly_mod(base_coeffs, modulus_coeffs, p)
    
    while exp > 0:
        if exp % 2 == 1:
            # result = result * base mod modulus
            new_len = len(result) + len(base) - 1
            new_coeffs = [0] * new_len
            for i in range(len(result)):
                for j in range(len(base)):
                    new_coeffs[i + j] = (new_coeffs[i + j] + result[i] * base[j]) % p
            result = poly_mod(new_coeffs, modulus_coeffs, p)
        
        # base = base * base mod modulus
        new_len = len(base) + len(base) - 1
        new_coeffs = [0] * new_len
        for i in range(len(base)):
            for j in range(len(base)):
                new_coeffs[i + j] = (new_coeffs[i + j] + base[i] * base[j]) % p
        base = poly_mod(new_coeffs, modulus_coeffs, p)
        
        exp //= 2
    
    return result


def is_primitive_polynomial(coeffs, p, n):
    """
    判断 Fₚ[x] 中的 n 次首一多项式是否为本原多项式
    
    条件：x 在 Fₚ[x]/(f(x)) 中的阶为 pⁿ - 1
    
    即 x^(pⁿ-1) ≡ 1 (mod f(x)) 且对所有 pⁿ-1 的真因子 d，x^d ≢ 1 (mod f(x))
    """
    order = p ** n - 1
    
    # 检查 x^(pⁿ-1) ≡ 1 (mod f)
    x_pow = poly_pow_mod([0, 1], order, coeffs, p)  # x^order mod f
    if len(x_pow) != 1 or x_pow[0] % p != 1:
        return False
    
    # 找 order 的所有素因子
    factors = set()
    temp = order
    for d in range(2, temp + 1):
        if d * d > temp:
            break
        while temp % d == 0:
            factors.add(d)
            temp //= d
    if temp > 1:
        factors.add(temp)
    
    # 检查 x^(order/q) ≢ 1 (mod f) 对每个素因子 q
    for q in factors:
        x_pow = poly_pow_mod([0, 1], order // q, coeffs, p)
        if len(x_pow) == 1 and x_pow[0] % p == 1:
            return False
    
    return True


def find_primitive_polynomial(p, n=5):
    """
    在 Fₚ 上搜索 n 次本原多项式
    
    搜索首一多项式 x^n + c_{n-1}x^{n-1} + ... + c₁x + c₀
    其中 c₀ ≠ 0（否则 x 是因子，不不可约）
    """
    # 系数格式：[c₀, c₁, ..., c_{n-1}, 1]（低次到高次，最高次为1）
    from itertools import product as iter_product
    
    # 遍历所有可能的系数组合
    # c₀ ≠ 0，c₁,...,c_{n-1} ∈ Fₚ，最高次系数 = 1
    for c0 in range(1, p):  # c₀ ≠ 0
        for coeffs_mid in iter_product(range(p), repeat=n - 1):
            # 构造多项式系数 [c₀, c₁, ..., c_{n-1}, 1]
            coeffs = [c0] + list(coeffs_mid) + [1]
            
            if is_primitive_polynomial(coeffs, p, n):
                # 转为可读字符串
                terms = []
                for i in range(len(coeffs) - 1, -1, -1):
                    c = coeffs[i]
                    if c == 0:
                        continue
                    if i == 0:
                        terms.append(str(c))
                    elif i == 1:
                        terms.append(f"x" if c == 1 else f"{c}x")
                    else:
                        terms.append(f"x^{i}" if c == 1 else f"{c}x^{i}")
                poly_str = " + ".join(terms)
                return coeffs, poly_str
    
    raise ValueError(f"在 F_{p} 上未找到 {n} 次本原多项式")


def lfsr_next_state(state, feedback_coeffs, p):
    """
    计算 LFSR 的下一个状态
    
    多项式 f(x) = x^n + c_{n-1}x^{n-1} + ... + c₁x + c₀
    递推关系：s_{t+n} + c_{n-1}s_{t+n-1} + ... + c₀s_t = 0
    即 s_{t+n} = -c_{n-1}s_{t+n-1} - ... - c₀s_t
    
    feedback_coeffs: [c₀, c₁, ..., c_{n-1}]（从低次到高次，不含最高次项1）
    state: [s₀, s₁, ..., s_{n-1}]
    
    新位 = Σ (-c_i) * s_i (mod p) = Σ (p - c_i) * s_i (mod p)
    """
    new_bit = sum((p - c) * s for c, s in zip(feedback_coeffs, state)) % p
    next_state = state[1:] + [new_bit]
    return next_state


def run_lfsr_simulation(p, initial_state=None, max_iterations=None):
    """运行 LFSR 仿真"""
    coeffs, poly_str = find_primitive_polynomial(p, n=5)
    
    # 反馈系数：去掉最高次项，取 c₀, c₁, ..., c₄
    # coeffs = [c₀, c₁, c₂, c₃, c₄, 1]
    feedback_coeffs = coeffs[:-1]  # [c₀, c₁, c₂, c₃, c₄]
    
    if initial_state is None:
        initial_state = [0, 0, 0, 0, 1]
    
    max_period = p ** 5 - 1
    
    if max_iterations is None:
        max_iterations = max_period + 10
    
    states = [initial_state.copy()]
    current_state = initial_state.copy()
    
    for i in range(max_iterations):
        next_state = lfsr_next_state(current_state, feedback_coeffs, p)
        
        if next_state == initial_state:
            states.append(next_state)
            period = len(states) - 1
            break
        
        states.append(next_state)
        current_state = next_state
    else:
        period = -1
    
    return states, period, max_period, poly_str


def print_markdown_table(p, states, period, max_period, poly_str, full_output=True):
    """打印 Markdown 格式的状态转移表"""
    
    print("=" * 100)
    print(f"F_{p} 上的5级LFSR")
    print("=" * 100)
    print()
    
    print(f"本原多项式：{poly_str}")
    print(f"理论最大周期：p⁵-1 = {max_period}")
    print(f"实际周期：{period}")
    print(f"周期验证：{'✓ 达到最大周期' if period == max_period else '✗ 未达到最大周期'}")
    print()
    
    if full_output and period <= 50:
        print("## 完整状态转移表")
        print()
        print("| 步骤 | 状态 (s₀, s₁, s₂, s₃, s₄) | 十进制值 |")
        print("|------|--------------------------|---------|")
        
        for i, state in enumerate(states[:-1]):
            decimal_val = sum(s * (p ** (4 - j)) for j, s in enumerate(state))
            state_str = ", ".join(map(str, state))
            print(f"| {i} | ({state_str}) | {decimal_val} |")
        
        print()
    
    print(f"总状态数：{period}（不包含重复的初态）")
    print(f"验证：{'✓' if period == max_period else '✗'} 周期 = p⁵-1 = {max_period}")
    print()


def main():
    """主函数"""
    
    print("=" * 100)
    print("实验6：5级LFSR状态转移全记录（修正版）")
    print("=" * 100)
    
    # 测试 F₂（完整输出）
    print("\n" + "#" * 100)
    print("# F₂ 上的5级LFSR")
    print("#" * 100 + "\n")
    
    states_2, period_2, max_2, poly_2 = run_lfsr_simulation(2)
    print_markdown_table(2, states_2, period_2, max_2, poly_2, full_output=True)
    
    # F₃（周期242，输出完整表）
    print("\n" + "#" * 100)
    print("# F₃ 上的5级LFSR")
    print("#" * 100 + "\n")
    
    states_3, period_3, max_3, poly_3 = run_lfsr_simulation(3)
    print_markdown_table(3, states_3, period_3, max_3, poly_3, full_output=True)
    
    # F₅（周期3124，只输出统计）
    print("\n" + "#" * 100)
    print("# F₅ 上的5级LFSR")
    print("#" * 100 + "\n")
    
    states_5, period_5, max_5, poly_5 = run_lfsr_simulation(5)
    print_markdown_table(5, states_5, period_5, max_5, poly_5, full_output=False)
    
    # 汇总
    print("\n" + "=" * 100)
    print("汇总")
    print("=" * 100)
    print()
    print(f"| 域 | 本原多项式 | 理论周期 p⁵-1 | 实际周期 | 验证 |")
    print(f"|---|----------|-------------|---------|------|")
    print(f"| F₂ | {poly_2} | {max_2} | {period_2} | {'✓' if period_2 == max_2 else '✗'} |")
    print(f"| F₃ | {poly_3} | {max_3} | {period_3} | {'✓' if period_3 == max_3 else '✗'} |")
    print(f"| F₅ | {poly_5} | {max_5} | {period_5} | {'✓' if period_5 == max_5 else '✗'} |")
    
    print("\n实验6完成")


if __name__ == "__main__":
    main()
