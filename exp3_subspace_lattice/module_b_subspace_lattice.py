#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验3：F₂⁴ 中的全各向同性子空间统计

任务：
1. 使用实验1的迹内积
2. 统计所有2维子空间中全各向同性的数量
3. 验证轨道计数公式
4. 输出奇异子空间与非奇异子空间对比表
"""

from sympy import symbols, Poly, GF
from itertools import combinations
import numpy as np


class FiniteFieldF2_4:
    """F₂⁴ 有限域实现（使用实验1的本原多项式 x⁴+x+1）"""
    
    def __init__(self):
        self.x = symbols('x')
        self.modulus = Poly(self.x**4 + self.x + 1, self.x, domain=GF(2))
        self.elements = self._generate_elements()
        self.trace_table = self._compute_trace_table()
    
    def _generate_elements(self):
        """生成所有16个元素"""
        elements = []
        for i in range(16):
            poly = Poly(0, self.x, domain=GF(2))
            temp = i
            power = 0
            while temp > 0:
                if temp % 2 == 1:
                    poly = poly + Poly(self.x**power, self.x, domain=GF(2))
                temp //= 2
                power += 1
            elements.append((i, poly))
        return elements
    
    def _compute_trace_table(self):
        """预计算迹"""
        trace_table = {}
        for i, poly in self.elements:
            trace_val = 0
            current = poly
            for k in range(4):
                trace_val = (trace_val + current.nth(0)) % 2
                if k < 3:
                    current = (current * current).rem(self.modulus)
            trace_table[i] = trace_val
        return trace_table
    
    def multiply(self, a_int, b_int):
        """有限域乘法"""
        a_poly = self.elements[a_int][1]
        b_poly = self.elements[b_int][1]
        product = (a_poly * b_poly).rem(self.modulus)
        
        for i, p in self.elements:
            if p == product:
                return i
        return 0
    
    def frobenius(self, a_int):
        """Frobenius映射：a → a²"""
        a_poly = self.elements[a_int][1]
        squared = (a_poly * a_poly).rem(self.modulus)
        
        for i, p in self.elements:
            if p == squared:
                return i
        return 0
    
    def trace(self, a_int):
        """获取迹"""
        return self.trace_table[a_int]


def trace_inner_product(field, u_int, v_int):
    """
    计算迹内积 ⟨u, v⟩ = Tr(u · v²)
    
    参数：
        field: F₂⁴ 有限域对象
        u_int, v_int: F₂⁴ 中的元素（整数表示 0-15）
    
    返回：
        迹内积的值（0或1）
    """
    # 计算 v²（Frobenius映射）
    v_squared = field.frobenius(v_int)
    
    # 计算 u · v²
    product = field.multiply(u_int, v_squared)
    
    # 计算迹
    return field.trace(product)


def generate_2d_subspaces(field_dim):
    """
    生成 F₂⁴ 中所有2维子空间
    
    注意：这里的向量是 F₂⁴ 的元素（16个），不是 F₂⁴ 作为 F₂ 上的4维空间
    2维子空间指的是 F₂⁴ 作为 F₂-向量空间的2维子空间
    """
    q = 2
    n = field_dim  # 4
    vector_space_size = q ** n  # 16
    
    # 生成所有非零向量（F₂⁴ 的非零元素）
    nonzero_vectors = list(range(1, vector_space_size))
    
    subspaces = []
    seen = set()
    
    # 遍历所有可能的基向量对
    for v1, v2 in combinations(nonzero_vectors, 2):
        # 检查线性无关：在F₂上，v2不能等于v1
        if v2 == v1:
            continue
        
        # 生成子空间的所有向量（F₂线性组合）
        # span{v1, v2} = {0, v1, v2, v1+v2}
        # F₂⁴ 上的加法是 XOR
        subspace_vectors = {0, v1, v2, v1 ^ v2}
        
        subspace_key = frozenset(subspace_vectors)
        
        if subspace_key not in seen:
            seen.add(subspace_key)
            subspaces.append({
                'basis': [v1, v2],
                'vectors': list(subspace_vectors)
            })
    
    return subspaces


def is_totally_isotropic(field, subspace):
    """
    检查子空间是否全各向同性
    
    迹内积 ⟨u, v⟩ = Tr(u · v²) 是半线性型（sesquilinear）：
    - ⟨u, cv⟩ = c² · ⟨u, v⟩（第二个变量半线性）
    - ⟨cu, v⟩ = c · ⟨u, v⟩（第一个变量线性）
    - ⟨u, v⟩ ≠ ⟨v, u⟩ 一般情况下（非对称）
    
    因此全各向同性条件需要检查所有有序对 (u, v)，而非仅 i ≤ j
    """
    vectors = subspace['vectors']
    
    for i in range(len(vectors)):
        for j in range(len(vectors)):
            u = vectors[i]
            v = vectors[j]
            
            # 计算迹内积 ⟨u, v⟩ = Tr(u · v²)
            inner_prod = trace_inner_product(field, u, v)
            
            if inner_prod != 0:
                return False
    
    return True


def main():
    """主函数"""
    
    print("=" * 80)
    print("实验3：F₂⁴ 中的全各向同性子空间统计")
    print("=" * 80)
    print()
    
    # 初始化有限域
    field = FiniteFieldF2_4()
    print("✓ 已构造 F₂⁴，本原多项式：x⁴ + x + 1")
    print()
    
    # 生成所有2维子空间
    print("1. 生成所有2维子空间")
    print("-" * 80)
    
    subspaces = generate_2d_subspaces(4)
    print(f"总2维子空间数：{len(subspaces)}")
    print()
    
    # 统计全各向同性子空间
    print("2. 全各向同性子空间统计")
    print("-" * 80)
    
    totally_isotropic = []
    non_isotropic = []
    
    for i, subspace in enumerate(subspaces):
        if is_totally_isotropic(field, subspace):
            totally_isotropic.append(subspace)
        else:
            non_isotropic.append(subspace)
    
    print(f"\n全各向同性子空间数：{len(totally_isotropic)}")
    print(f"非各向同性子空间数：{len(non_isotropic)}")
    print(f"总计：{len(totally_isotropic) + len(non_isotropic)}")
    print()
    
    # 输出全各向同性子空间的详细信息
    if totally_isotropic:
        print("3. 全各向同性子空间列表")
        print("-" * 80)
        for i, subspace in enumerate(totally_isotropic, 1):
            basis = subspace['basis']
            vectors = subspace['vectors']
            print(f"\n子空间 {i}:")
            print(f"  基向量：{basis}")
            print(f"  所有向量：{vectors}")
            
            # 验证内积
            print(f"  内积验证：")
            all_zero = True
            for j in range(len(vectors)):
                for k in range(j, len(vectors)):
                    u = vectors[j]
                    v = vectors[k]
                    ip = trace_inner_product(field, u, v)
                    if ip != 0:
                        print(f"    ✗ ⟨{u}, {v}⟩ = {ip}")
                        all_zero = False
            if all_zero:
                print(f"  ✓ 所有内积为0")
    
    # 理论验证
    print("\n4. 理论验证")
    print("-" * 80)
    
    # q-高斯系数：2维子空间总数
    # binom{4}{2}_2 = (2⁴-1)(2³-1) / ((2²-1)(2-1)) = 15×7 / (3×1) = 35
    total_2d_subspaces = 35
    print(f"\n理论2维子空间总数：binom{{4}}{{2}}_2 = {total_2d_subspaces}")
    print(f"实际计算结果：{len(subspaces)}")
    print(f"验证：{'✓' if len(subspaces) == total_2d_subspaces else '✗'}")
    
    # 奇异子空间与非奇异子空间对比表
    print("\n5. 奇异子空间与非奇异子空间数量对比表")
    print("-" * 80)
    
    print("\n| 类型 | 数量 | 占比 | 说明 |")
    print("|------|------|------|------|")
    print(f"| 奇异子空间（全各向同性） | {len(totally_isotropic)} | {len(totally_isotropic)/len(subspaces)*100:.1f}% | 子空间内任意向量正交 |")
    print(f"| 非奇异子空间 | {len(non_isotropic)} | {len(non_isotropic)/len(subspaces)*100:.1f}% | 存在非正交向量对 |")
    print(f"| 总计 | {len(subspaces)} | 100% | F₂⁴ 的所有2维子空间 |")
    
    print("\n" + "=" * 80)
    print("实验3完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
