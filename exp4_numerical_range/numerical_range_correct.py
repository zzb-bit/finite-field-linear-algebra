#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验4修正：有限域矩阵数值域的离散仿真与可视化

按照文献 (Camenga 2021) 的正确定义：
- 工作域：F_{q^2}，视为 F_q 的二次扩域
- 伴随映射（conjugation）：x̄ = x^q（Frobenius 自同构）
- Hermite 内积：<u, v> = Σ u_i^q · v_i，值在 F_{q^2} 中
- 数值域：W(A) = { <Ax, x> / <x, x> : x ∈ F_{q^2}^n \ {0}, <x,x> ≠ 0 }
  等价于 W(A) = { <Ax, x> : x ∈ F_{q^2}^n, <x,x> = 1 }

测试域：
  - F_4 = F_{2^2}：本原多项式 x^2 + x + 1，q=2，数值域最多 4 个值
  - F_9 = F_{3^2}：本原多项式 x^2 + 1，  q=3，数值域最多 9 个值
  - F_16 = F_{4^2}：本原多项式 x^2 + x + α，q=4，数值域最多 16 个值
"""

import numpy as np
import matplotlib.pyplot as plt
from sympy import symbols, Poly, GF
from itertools import product as iter_product
from collections import Counter

# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 第一部分：通用有限域类
# ============================================================

class GaloisField:
    """
    通用有限域 F_{p^n} 实现
    
    元素用整数表示：将整数按 p 进制展开，第 i 位对应 α^i 的系数
    例如 F_4 中：0→0, 1→1, 2→α, 3→α+1
    """

    def __init__(self, p, n, irred_coeffs):
        """
        参数：
            p: 素数（特征）
            n: 扩张次数
            irred_coeffs: 不可约多项式的系数列表，从低次到高次
                         例如 x^2 + x + 1 → [1, 1, 1]
        """
        self.p = p
        self.n = n
        self.q = p ** n
        self.x = symbols('x')

        # 构造不可约多项式
        poly_expr = sum(c * self.x**i for i, c in enumerate(irred_coeffs))
        self.modulus = Poly(poly_expr, self.x, domain=GF(p))

        # 预计算所有元素的多项式表示
        self._elem_polys = {}
        for i in range(self.q):
            self._elem_polys[i] = self._int_to_poly(i)

        # 预计算加法表和乘法表
        self._add_table = {}
        self._mul_table = {}
        self._inv_table = {}
        self._frob_table = {}  # Frobenius: x → x^p

        self._build_tables()

    def _int_to_poly(self, val):
        """整数 → 多项式"""
        poly = Poly(0, self.x, domain=GF(self.p))
        temp = val
        power = 0
        while temp > 0:
            coeff = temp % self.p
            if coeff != 0:
                poly = poly + Poly(coeff * self.x**power, self.x, domain=GF(self.p))
            temp //= self.p
            power += 1
        return poly

    def _poly_to_int(self, poly):
        """多项式 → 整数"""
        result = 0
        for i in range(self.n):
            coeff = poly.nth(i) % self.p
            result += coeff * (self.p ** i)
        return result

    def _build_tables(self):
        """预计算加法、乘法、逆元、Frobenius 表"""
        # 加法表（XOR in F_{p^n} when p=2, otherwise mod p polynomial addition）
        for a in range(self.q):
            for b in range(self.q):
                # 加法：多项式系数逐项模 p 相加
                sum_poly = self._elem_polys[a] + self._elem_polys[b]
                # 不需要取模（加法不会增加次数）
                self._add_table[(a, b)] = self._poly_to_int(sum_poly)

        # 乘法表
        for a in range(self.q):
            for b in range(self.q):
                prod = (self._elem_polys[a] * self._elem_polys[b]).rem(self.modulus)
                self._mul_table[(a, b)] = self._poly_to_int(prod)

        # 逆元表（0 没有逆元）
        for a in range(1, self.q):
            for b in range(1, self.q):
                if self._mul_table[(a, b)] == 1:
                    self._inv_table[a] = b
                    break

        # Frobenius 表：x → x^p
        for a in range(self.q):
            frob = (self._elem_polys[a] ** self.p).rem(self.modulus)
            self._frob_table[a] = self._poly_to_int(frob)

    def add(self, a, b):
        return self._add_table[(a, b)]

    def mul(self, a, b):
        return self._mul_table[(a, b)]

    def inv(self, a):
        if a == 0:
            raise ZeroDivisionError("0 has no inverse in finite field")
        return self._inv_table[a]

    def frobenius(self, a):
        """Frobenius 映射：a → a^p"""
        return self._frob_table[a]

    def frobenius_pow(self, a, k):
        """Frobenius 的 k 次复合：a → a^{p^k}"""
        result = a
        for _ in range(k):
            result = self.frobenius(result)
        return result

    def conjugate(self, a, subfield_deg=None):
        """
        共轭映射（F_q-共轭）
        
        如果 subfield_deg = m，则共轭是 x → x^{p^m} = x^q，其中 q = p^m
        这是 F_{p^n} 相对于子域 F_{p^m} 的 Frobenius 自同构
        
        默认 subfield_deg = n//2，即把 F_{p^n} 视为 F_{p^{n/2}} 的二次扩域
        （仅当 n 为偶数时有意义）
        
        Camenga 2021 的数值域定义要求：
        - 工作域 K = F_{q^2}（q 为素数幂）
        - 共轭 x̄ = x^q（K 上的 F_q-自同构，阶为2）
        - Hermite 内积 <u,v> = Σ ū_i v_i
        """
        if subfield_deg is None:
            subfield_deg = self.n // 2
        return self.frobenius_pow(a, subfield_deg)

    def neg(self, a):
        """负元：-a"""
        if self.p == 2:
            return a  # 特征 2 时 -a = a
        return self._add_table.get((a, a), 0)  # -a = (p-a)，用加法逆元
        # 更准确的做法
        for b in range(self.q):
            if self.add(a, b) == 0:
                return b
        return 0

    def scalar_mul(self, c, a):
        """标量乘法：c·a，其中 c ∈ F_p，a ∈ F_{p^n}"""
        if c == 0:
            return 0
        result = 0
        for _ in range(c):
            result = self.add(result, a)
        return result

    def power(self, a, k):
        """a^k"""
        if k == 0:
            return 1
        result = a
        for _ in range(k - 1):
            result = self.mul(result, a)
        return result

    def trace(self, a):
        """迹映射 Tr_{F_{p^n}/F_p}(a) = a + a^p + a^{p^2} + ... + a^{p^{n-1}}"""
        result = 0
        current = a
        for _ in range(self.n):
            result = self.add(result, current)
            current = self.frobenius(current)
        return result

    def elem_to_str(self, a):
        """将元素转为可读字符串"""
        if a == 0:
            return "0"
        if a == 1:
            return "1"
        poly = self._elem_polys[a]
        terms = []
        for i in range(self.n):
            c = poly.nth(i) % self.p
            if c != 0:
                if i == 0:
                    terms.append(str(c))
                elif i == 1:
                    terms.append("α" if c == 1 else f"{c}α")
                else:
                    terms.append(f"α^{i}" if c == 1 else f"{c}α^{i}")
        return " + ".join(terms)

    def elem_to_latex(self, a):
        """将元素转为 LaTeX 字符串"""
        if a == 0:
            return "0"
        if a == 1:
            return "1"
        poly = self._elem_polys[a]
        terms = []
        for i in range(self.n):
            c = poly.nth(i) % self.p
            if c != 0:
                if i == 0:
                    terms.append(str(c))
                elif i == 1:
                    terms.append("\\alpha" if c == 1 else f"{c}\\alpha")
                else:
                    terms.append(f"\\alpha^{{{i}}}" if c == 1 else f"{c}\\alpha^{{{i}}}")
        return " + ".join(terms)


# ============================================================
# 第二部分：Hermite 内积与数值域
# ============================================================

def hermite_inner_product(field, u_vec, v_vec, subfield_deg=None):
    """
    计算 Hermite 内积 <u, v> = Σ ū_i · v_i
    
    其中 ū_i = u_i^q 是 F_q-共轭（在 F_{q^2} 视角下）
    q = p^{subfield_deg}，subfield_deg 默认 = n//2
    
    Camenga 2021 定义：工作域 K = F_{q^2}，共轭 x̄ = x^q
    """
    result = 0
    for i in range(len(u_vec)):
        u_conj = field.conjugate(u_vec[i], subfield_deg)
        prod = field.mul(u_conj, v_vec[i])
        result = field.add(result, prod)
    return result


def compute_numerical_range(field, A, subfield_deg=None):
    """
    计算矩阵 A 在 F_{q^2} 上的数值域
    
    W(A) = { <Ax, x> / <x, x> : x ≠ 0, <x,x> ≠ 0 }
    
    参数：
        field: F_{q^2} 域对象
        A: n×n 矩阵
        subfield_deg: 子域扩张次数 m（共轭用 x → x^{p^m}）
    
    返回：
        (w_set, w_list, details)
    """
    q2 = field.q
    n = len(A)

    all_vectors = []
    for vec in iter_product(range(q2), repeat=n):
        if all(v == 0 for v in vec):
            continue
        all_vectors.append(list(vec))

    w_set = set()
    w_list = []
    details = []

    for x_vec in all_vectors:
        Ax = [0] * n
        for i in range(n):
            for j in range(n):
                prod = field.mul(A[i][j], x_vec[j])
                Ax[i] = field.add(Ax[i], prod)

        num = hermite_inner_product(field, Ax, x_vec, subfield_deg)
        den = hermite_inner_product(field, x_vec, x_vec, subfield_deg)

        if den == 0:
            continue

        den_inv = field.inv(den)
        w = field.mul(num, den_inv)

        w_set.add(w)
        w_list.append(w)
        details.append({
            'x': x_vec, 'Ax': Ax,
            'numerator': num, 'denominator': den, 'w': w
        })

    return w_set, w_list, details


def compute_numerical_range_fast(field, A, subfield_deg=None):
    """
    快速计算数值域（不保存 details）
    """
    q2 = field.q
    n = len(A)

    w_set = set()
    w_list = []

    for vec in iter_product(range(q2), repeat=n):
        x_vec = list(vec)
        xx = hermite_inner_product(field, x_vec, x_vec, subfield_deg)
        if xx == 0:
            continue

        Ax = [0] * n
        for i in range(n):
            for j in range(n):
                prod = field.mul(A[i][j], x_vec[j])
                Ax[i] = field.add(Ax[i], prod)

        num = hermite_inner_product(field, Ax, x_vec, subfield_deg)
        w = field.mul(num, field.inv(xx))
        w_set.add(w)
        w_list.append(w)

    return w_set, w_list


# ============================================================
# 第三部分：可视化
# ============================================================

def plot_numerical_range(field, A, matrix_name, filename, subfield_deg=None):
    """绘制数值域散点图"""
    w_set, w_list = compute_numerical_range_fast(field, A, subfield_deg)
    q2 = field.q

    counts = Counter(w_list)

    print(f"\n{'='*60}")
    print(f"矩阵：{matrix_name}")
    print(f"域：F_{{{q2}}}")
    print(f"数值域点数：{len(w_set)} / {q2}")
    print(f"占有率：{len(w_set)/q2*100:.1f}%")
    print(f"点集详情：")
    for elem in sorted(counts.keys()):
        print(f"  {field.elem_to_str(elem)} (int={elem}): {counts[elem]} 次")
    if len(w_set) < q2:
        missing = set(range(q2)) - w_set
        missing_str = [field.elem_to_str(m) for m in sorted(missing)]
        print(f"  空洞（缺失值）：{missing_str}")
    print(f"{'='*60}")

    # 绘图
    if q2 <= 16:
        # 小域：用二维坐标展示
        n_prime = field.n  # 扩张次数
        p = field.p

        fig, ax = plt.subplots(figsize=(10, 10))

        # 为每个元素分配坐标
        # 对于 F_{p^n}，用 (系数向量) 映射到网格
        if n_prime == 2:
            # F_{p^2}：用 (常数项, α系数) 作为坐标
            for elem in range(q2):
                poly = field._elem_polys[elem]
                a = poly.nth(0) % p  # 常数项
                b = poly.nth(1) % p  # α 系数

                if elem in counts:
                    count = counts[elem]
                    ax.scatter(a, b, s=300 + count*15, c='red', alpha=0.7,
                              edgecolors='black', linewidth=2, zorder=5)
                    label = f"{field.elem_to_str(elem)}\n({count})"
                    ax.annotate(label, (a, b),
                               textcoords="offset points", xytext=(0, 15),
                               ha='center', fontsize=11, fontweight='bold')
                else:
                    ax.scatter(a, b, s=200, c='lightgray', alpha=0.4,
                              edgecolors='gray', linewidth=1, zorder=1, marker='x')
                    label = f"{field.elem_to_str(elem)}\n(missing)"
                    ax.annotate(label, (a, b),
                               textcoords="offset points", xytext=(0, 15),
                               ha='center', fontsize=10, color='gray')

            ax.set_xlim(-0.5, p - 0.5)
            ax.set_ylim(-0.5, p - 0.5)
            ax.set_xticks(range(p))
            ax.set_yticks(range(p))
            ax.set_xlabel('constant term', fontsize=12)
            ax.set_ylabel(r'$\alpha$ coefficient', fontsize=12)

        else:
            # n > 2 的情况：用简单的整数编号
            for elem in range(q2):
                if elem in counts:
                    count = counts[elem]
                    ax.scatter(elem % 4, elem // 4, s=200 + count*10, c='red', alpha=0.7,
                              edgecolors='black', linewidth=2, zorder=5)
                else:
                    ax.scatter(elem % 4, elem // 4, s=150, c='lightgray', alpha=0.4,
                              edgecolors='gray', linewidth=1, zorder=1, marker='x')

        ratio = len(w_set) / q2 * 100
        ax.set_title(f'Numerical Range W(A) over $F_{{{q2}}}$\n{matrix_name}\n'
                     f'Coverage: {len(w_set)}/{q2} = {ratio:.1f}%',
                     fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        if len(w_set) < q2:
            ax.text(0.02, 0.98,
                   f'HOLE DETECTED: {q2 - len(w_set)} missing values',
                   transform=ax.transAxes, fontsize=12,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
        else:
            ax.text(0.02, 0.98,
                   'Saturation (Complete)',
                   transform=ax.transAxes, fontsize=12,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  图已保存：{filename}")

    return w_set, w_list


# ============================================================
# 第四部分：主实验
# ============================================================

def main():
    print("=" * 70)
    print("实验4修正：有限域矩阵数值域——按文献定义重新计算")
    print("=" * 70)

    # ======== 测试 F_4 = F_{2^2} ========
    print("\n" + "#" * 70)
    print("# F_4 = F_{2^2} 测试")
    print("#" * 70)

    F4 = GaloisField(2, 2, [1, 1, 1])  # x^2 + x + 1
    print(f"F_4 元素：")
    for i in range(4):
        print(f"  {i} → {F4.elem_to_str(i)}")

    # 验证 F_4 运算
    print(f"\nF_4 乘法表验证：")
    print(f"  α · α = {F4.elem_to_str(F4.mul(2, 2))}")  # 应为 α+1=3
    print(f"  α · (α+1) = {F4.elem_to_str(F4.mul(2, 3))}")  # 应为 1
    print(f"  (α+1) · (α+1) = {F4.elem_to_str(F4.mul(3, 3))}")  # 应为 α

    # 共轭验证：F_4 = F_{2^2}，共轭 x → x^2（subfield_deg=1）
    print(f"\nF_4 共轭验证（x → x^2，subfield_deg=1）：")
    for i in range(4):
        print(f"  conj({F4.elem_to_str(i)}) = {F4.elem_to_str(F4.conjugate(i, subfield_deg=1))}")
    print("α ↔ α+1 互为共轭 ✓")

    # F_4 上的 2×2 矩阵测试
    # α = 2, α+1 = 3
    matrices_F4 = [
        ("Zero matrix", [[0, 0], [0, 0]]),
        ("Identity I", [[1, 0], [0, 1]]),
        ("Nilpotent N", [[0, 1], [0, 0]]),
        ("Scalar α·I", [[2, 0], [0, 2]]),
        ("Diagonal diag(α, α+1)", [[2, 0], [0, 3]]),
        ("Anti-diagonal", [[0, 1], [1, 0]]),
        ("Full matrix [[1,α],[α+1,1]]", [[1, 2], [3, 1]]),
        ("Matrix [[α,1],[1,α]]", [[2, 1], [1, 2]]),
    ]

    results_F4 = []
    for name, A in matrices_F4:
        w_set, w_list = plot_numerical_range(F4, A, name,
                                              f"numerical_range_F4_{name.replace(' ','_').replace('[','').replace(']','').replace(',','').replace('·','')}.png",
                                              subfield_deg=1)
        results_F4.append((name, A, len(w_set), 4, len(w_set)/4*100))

    # ======== 测试 F_9 = F_{3^2} ========
    print("\n" + "#" * 70)
    print("# F_9 = F_{3^2} 测试")
    print("#" * 70)

    F9 = GaloisField(3, 2, [1, 0, 1])  # x^2 + 1（在 F_3 上不可约）
    print(f"F_9 元素：")
    for i in range(9):
        print(f"  {i} → {F9.elem_to_str(i)}")

    # 验证 F_9 运算
    print(f"\nF_9 乘法验证：")
    print(f"  α · α = {F9.elem_to_str(F9.mul(2, 2))}")  # x^2 = -1 = 2 mod 3
    print(f"  2 · α = {F9.elem_to_str(F9.mul(2, 2))}")

    # 共轭验证：F_9 = F_{3^2}，共轭 x → x^3（subfield_deg=1）
    print(f"\nF_9 共轭验证（x → x^3，subfield_deg=1）：")
    for i in range(9):
        conj = F9.conjugate(i, subfield_deg=1)
        print(f"  conj({F9.elem_to_str(i)}) = {F9.elem_to_str(conj)}")

    # F_9 上的 2×2 矩阵测试
    matrices_F9 = [
        ("Identity I", [[1, 0], [0, 1]]),
        ("Nilpotent N", [[0, 1], [0, 0]]),
        ("Scalar 2·I", [[2, 0], [0, 2]]),
        ("Diagonal diag(1, 2)", [[1, 0], [0, 2]]),
        ("Diagonal diag(α, 2α)", [[2, 0], [0, 4]]),
    ]

    results_F9 = []
    for name, A in matrices_F9:
        w_set, w_list = plot_numerical_range(F9, A, name,
                                              f"numerical_range_F9_{name.replace(' ','_').replace('[','').replace(']','').replace(',','').replace('·','')}.png",
                                              subfield_deg=1)
        results_F9.append((name, A, len(w_set), 9, len(w_set)/9*100))

    # ======== 测试 F_16 = F_{4^2} ========
    print("\n" + "#" * 70)
    print("# F_16 = F_{4^2} 测试")
    print("#" * 70)

    # F_16 = F_2[x]/(x^4 + x + 1)，但作为 F_4 的二次扩域
    # 我们直接用 F_2[x]/(x^4+x+1) 构造 F_16
    F16 = GaloisField(2, 4, [1, 1, 0, 0, 1])  # x^4 + x + 1

    print(f"F_16 元素（部分）：")
    for i in range(16):
        print(f"  {i} → {F16.elem_to_str(i)}")

    # 共轭验证：在 F_16 = F_{4^2} 视角下，共轭是 x^4 = x^{2^2}（subfield_deg=2）
    print(f"\nF_16 共轭验证（x → x^4，即 F_4-共轭，subfield_deg=2）：")
    for i in range(16):
        conj = F16.conjugate(i, subfield_deg=2)
        if conj != i:
            print(f"  conj({F16.elem_to_str(i)}) = {F16.elem_to_str(conj)}")

    # F_16 上的 2×2 矩阵测试
    # 选取几个有代表性的矩阵
    matrices_F16 = [
        ("Identity", [[1, 0], [0, 1]]),
        ("Nilpotent", [[0, 1], [0, 0]]),
        ("Diagonal diag(α, α^2)", [[2, 0], [0, 4]]),
        ("Scalar α·I", [[2, 0], [0, 2]]),
        ("Full matrix [[α,1],[1,α]]", [[2, 1], [1, 2]]),
    ]

    results_F16 = []
    for name, A in matrices_F16:
        w_set, w_list = plot_numerical_range(F16, A, name,
                                              f"numerical_range_F16_{name.replace(' ','_').replace('[','').replace(']','').replace(',','').replace('·','')}.png",
                                              subfield_deg=2)
        results_F16.append((name, A, len(w_set), 16, len(w_set)/16*100))

    # ======== 汇总结果 ========
    print("\n" + "=" * 70)
    print("汇总结果")
    print("=" * 70)

    print("\n--- F_4 数值域 ---")
    print(f"{'矩阵':<35} {'点数':>5} {'总数':>5} {'占有率':>8}")
    print("-" * 60)
    for name, A, pts, total, pct in results_F4:
        print(f"{name:<35} {pts:>5} {total:>5} {pct:>7.1f}%")

    print("\n--- F_9 数值域 ---")
    print(f"{'矩阵':<35} {'点数':>5} {'总数':>5} {'占有率':>8}")
    print("-" * 60)
    for name, A, pts, total, pct in results_F9:
        print(f"{name:<35} {pts:>5} {total:>5} {pct:>7.1f}%")

    print("\n--- F_16 数值域 ---")
    print(f"{'矩阵':<35} {'点数':>5} {'总数':>5} {'占有率':>8}")
    print("-" * 60)
    for name, A, pts, total, pct in results_F16:
        print(f"{name:<35} {pts:>5} {total:>5} {pct:>7.1f}%")

    # 检查哪些矩阵存在空洞
    print("\n--- 空洞现象汇总 ---")
    all_results = [(f"F_4: {n}", p, t, pc) for n, _, p, t, pc in results_F4] + \
                  [(f"F_9: {n}", p, t, pc) for n, _, p, t, pc in results_F9] + \
                  [(f"F_16: {n}", p, t, pc) for n, _, p, t, pc in results_F16]

    has_hole = [(n, p, t, pc) for n, p, t, pc in all_results if p < t]
    if has_hole:
        print("发现空洞的矩阵：")
        for name, pts, total, pct in has_hole:
            print(f"  {name}: {pts}/{total} = {pct:.1f}%")
    else:
        print("未发现空洞（所有矩阵的数值域均达到饱和）")

    print("\n" + "=" * 70)
    print("实验4修正完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
