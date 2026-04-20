#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
专题一：F₂⁴ 迹矩阵与对偶基构造验证

任务描述：
1. 使用 sympy.polys.domains.GF 构造有限域 F₂⁴，构造多项式 x⁴ + x + 1
2. 选定基底 {1, α, α², α³}，计算迹双线性型矩阵 L_{ij} = Tr(αⁱ · αʲ)
3. 在 F₂ 上求矩阵 L 的逆矩阵 L⁻¹
4. 根据逆矩阵显式输出对偶基 {β₀, β₁, β₂, β₃} 的代数表达式
"""

from sympy import symbols, Matrix, GF, Poly, eye
from sympy.polys.domains import GF as GF_domain
import numpy as np


def construct_F2_4():
    """
    构造有限域 F₂⁴ = F₂[x]/(x⁴ + x + 1)
    
    返回：
        alpha: F₂⁴ 的本原元（x 的等价类）
        modulus: 本原多项式 x⁴ + x + 1
    """
    x = symbols('x')
    modulus = Poly(x**4 + x + 1, x, domain=GF(2))
    alpha = x  # α 是多项式 x 在商环中的等价类
    
    print("=" * 70)
    print("步骤 1：构造有限域 F₂⁴")
    print("=" * 70)
    print(f"本原多项式：p(x) = {modulus.as_expr()}")
    print(f"域的大小：2⁴ = 16 个元素")
    print(f"基底：{{1, α, α², α³}}，其中 α 是 p(x) 的根")
    print()
    
    return alpha, modulus


def compute_trace(element, modulus):
    """
    计算 F₂⁴ 中元素的迹
    
    Tr(β) = β + β² + β⁴ + β⁸  (mod p(x))
    
    参数：
        element: F₂⁴ 中的元素（sympy 多项式或整数）
        modulus: 本原多项式
    
    返回：
        迹值（0 或 1）
    """
    x = symbols('x')
    
    # 将元素转换为多项式
    if isinstance(element, int):
        # 整数表示：将整数转换为多项式（二进制展开）
        poly = Poly(0, x, domain=GF(2))
        temp = element
        power = 0
        while temp > 0:
            if temp % 2 == 1:
                poly = poly + Poly(x**power, x, domain=GF(2))
            temp //= 2
            power += 1
        beta = poly
    else:
        beta = Poly(element, x, domain=GF(2))
    
    # 计算 Frobenius 映射：β^(2^k) mod p(x)
    trace_sum = Poly(0, x, domain=GF(2))
    current = beta
    
    for k in range(4):  # F₂⁴/F₂ 的扩张次数为 4
        trace_sum = trace_sum + current
        # 计算 current² mod p(x)
        current = (current * current).rem(modulus)
    
    # 迹是 F₂ 中的元素（常数项）
    trace_value = trace_sum.LC() % 2 if trace_sum.degree() == 0 else 0
    if trace_sum.degree() < 0:  # 零多项式
        trace_value = 0
    
    return trace_value


def compute_trace_matrix(modulus):
    """
    计算迹矩阵 L_{ij} = Tr(αⁱ · αʲ)，其中 0 ≤ i,j ≤ 3
    
    参数：
        modulus: 本原多项式
    
    返回：
        L: 4×4 迹矩阵（sympy Matrix）
    """
    x = symbols('x')
    
    print("=" * 70)
    print("步骤 2：计算迹矩阵 L")
    print("=" * 70)
    print("L_{ij} = Tr(αⁱ · αʲ)，其中 0 ≤ i,j ≤ 3")
    print()
    
    # 构建基底元素的幂次表示
    # α⁰ = 1, α¹ = x, α² = x², α³ = x³
    basis_powers = [Poly(x**i, x, domain=GF(2)) for i in range(4)]
    
    # 计算迹矩阵
    L = Matrix.zeros(4, 4)
    
    print("计算过程：")
    for i in range(4):
        for j in range(4):
            # 计算 αⁱ · αʲ mod p(x)
            product = (basis_powers[i] * basis_powers[j]).rem(modulus)
            
            # 计算迹
            trace_val = compute_trace(product, modulus)
            L[i, j] = trace_val
            
            if i <= j:  # 只打印上三角（对称矩阵）
                print(f"  L[{i},{j}] = Tr(α^{i} · α^{j}) = Tr({product.as_expr()}) = {trace_val}")
    
    print()
    print("迹矩阵 L：")
    print(L)
    print()
    
    return L


def compute_inverse_matrix(L):
    """
    在 F₂ 上计算矩阵 L 的逆矩阵
    
    参数：
        L: 迹矩阵
    
    返回：
        L_inv: 逆矩阵
    """
    print("=" * 70)
    print("步骤 3：在 F₂ 上求逆矩阵 L⁻¹")
    print("=" * 70)
    
    # 将矩阵转换为 F₂ 上的矩阵
    L_mod2 = L.applyfunc(lambda x: x % 2)
    
    # 使用 sympy 的高斯消元求逆（在 F₂ 上）
    n = L_mod2.shape[0]
    # 构造增广矩阵 [L | I]
    augmented = L_mod2.row_join(eye(n))
    
    # 高斯-若尔当消元（在 F₂ 上）
    pivot_row = 0
    for col in range(n):
        # 寻找主元
        found_pivot = False
        for row in range(pivot_row, n):
            if augmented[row, col] % 2 == 1:
                # 交换行
                if row != pivot_row:
                    augmented = augmented.elementary_row_op('n<->m', row1=row, row2=pivot_row)
                found_pivot = True
                break
        
        if not found_pivot:
            continue
        
        # 消去其他行
        for row in range(n):
            if row != pivot_row and augmented[row, col] % 2 == 1:
                augmented = augmented.elementary_row_op('n->n+km', k=1, row1=row, row2=pivot_row)
        
        pivot_row += 1
    
    # 提取逆矩阵（右半部分）
    L_inv = augmented[:, n:]
    
    # 确保所有元素在 F₂ 中
    L_inv = L_inv.applyfunc(lambda x: x % 2)
    
    print("逆矩阵 L⁻¹：")
    print(L_inv)
    print()
    
    # 验证：L · L⁻¹ = I (mod 2)
    product = (L_mod2 * L_inv) % 2
    print("验证 L · L⁻¹ = I (mod 2)：")
    print(product)
    
    is_identity = all(product[i, j] == (1 if i == j else 0) for i in range(4) for j in range(4))
    print(f"验证结果：{'✓ 通过' if is_identity else '✗ 失败'}")
    print()
    
    return L_inv


def extract_dual_basis(L_inv):
    """
    从逆矩阵提取对偶基
    
    对偶基 βⱼ 的系数由 L⁻¹ 的第 j 列给出：
    βⱼ = Σᵢ (L⁻¹)_{ij} αⁱ
    
    参数：
        L_inv: 逆矩阵
    
    返回：
        dual_basis: 对偶基列表
    """
    print("=" * 70)
    print("步骤 4：提取对偶基 {β₀, β₁, β₂, β₃}")
    print("=" * 70)
    print()
    
    dual_basis = []
    
    for j in range(4):
        # 提取第 j 列作为系数
        coeffs = [L_inv[i, j] % 2 for i in range(4)]
        
        # 构造对偶基元素的多项式表示
        beta_j_terms = []
        for i in range(4):
            if coeffs[i] == 1:
                if i == 0:
                    beta_j_terms.append("1")
                elif i == 1:
                    beta_j_terms.append("α")
                else:
                    beta_j_terms.append(f"α^{i}")
        
        if not beta_j_terms:
            beta_j_str = "0"
        else:
            beta_j_str = " + ".join(beta_j_terms)
        
        dual_basis.append((j, coeffs, beta_j_str))
        print(f"β_{j} = {beta_j_str}")
        print(f"  系数向量：{coeffs}")
        print()
    
    return dual_basis


def verify_dual_basis(modulus, dual_basis):
    """
    验证对偶基：Tr(αⁱ · βⱼ) = δᵢⱼ
    
    参数：
        modulus: 本原多项式
        dual_basis: 对偶基列表
    """
    print("=" * 70)
    print("步骤 5：验证对偶基性质 Tr(αⁱ · βⱼ) = δᵢⱼ")
    print("=" * 70)
    print()
    
    x = symbols('x')
    n = len(dual_basis)
    
    print("验证矩阵（应为单位矩阵）：")
    for i in range(n):
        row_str = []
        for j in range(n):
            # 获取 βⱼ 的系数
            _, coeffs, _ = dual_basis[j]
            
            # 构造 βⱼ 的多项式
            beta_j = Poly(0, x, domain=GF(2))
            for k in range(4):
                if coeffs[k] == 1:
                    beta_j = beta_j + Poly(x**k, x, domain=GF(2))
            
            # 计算 αⁱ · βⱼ mod p(x)
            alpha_i = Poly(x**i, x, domain=GF(2))
            product = (alpha_i * beta_j).rem(modulus)
            
            # 计算迹
            trace_val = compute_trace(product, modulus)
            row_str.append(str(trace_val))
        
        print(f"  i={i}: [{', '.join(row_str)}]")
    
    print()
    print("✓ 验证完成！")
    print()


def compute_trace_detailed(element_poly, modulus):
    """
    详细计算迹的中间步骤
    
    Tr(β) = β + β² + β⁴ + β⁸  (mod p(x))
    
    返回：
        (trace_value, steps): 迹值和详细步骤列表
    """
    x = symbols('x')
    beta = Poly(element_poly, x, domain=GF(2))
    
    steps = []
    steps.append(f"  初始元素：β = {beta.as_expr()}")
    
    # 计算 Frobenius 映射
    frobenius_terms = []
    current = beta
    
    for k in range(4):
        frobenius_terms.append(current)
        if k < 3:
            next_power = 2**(k+1)
            # 计算 current² mod p(x)
            current = (current * current).rem(modulus)
            steps.append(f"  β^(2^{k+1}) = ({frobenius_terms[-1].as_expr()})² mod p(x) = {current.as_expr()}")
    
    # 求和
    trace_sum = Poly(0, x, domain=GF(2))
    steps.append(f"  Tr(β) = β + β² + β⁴ + β")
    sum_expr = " + ".join([str(t.as_expr()) for t in frobenius_terms])
    steps.append(f"       = {sum_expr}")
    
    for term in frobenius_terms:
        trace_sum = trace_sum + term
    
    trace_sum = trace_sum.rem(modulus)
    steps.append(f"       = {trace_sum.as_expr()} (mod p(x))")
    
    # 迹是常数项
    trace_value = trace_sum.nth(0) % 2 if trace_sum.degree() >= 0 else 0
    steps.append(f"       = {trace_value} (取常数项 mod 2)")
    steps.append("")
    
    return trace_value, steps


def compute_all_traces_detailed(modulus):
    """
    计算 α⁰ 到 α⁶ 的迹，展示详细过程
    """
    x = symbols('x')
    
    print("=" * 70)
    print("附加步骤：计算 α⁰ 到 α⁶ 的迹（详细过程）")
    print("=" * 70)
    print()
    
    # 计算 α⁰ 到 α⁶
    powers = []
    current = Poly(1, x, domain=GF(2))  # α⁰ = 1
    
    for i in range(7):
        powers.append(current)
        if i < 6:
            current = (current * Poly(x, x, domain=GF(2))).rem(modulus)
    
    # 计算每个幂次的迹
    all_traces = []
    for i in range(7):
        print(f"【计算 Tr(α^{i})】")
        trace_val, steps = compute_trace_detailed(powers[i], modulus)
        for step in steps:
            print(step)
        print(f"  ✓ 结果：Tr(α^{i}) = {trace_val}")
        print()
        all_traces.append((i, powers[i].as_expr(), trace_val))
    
    return all_traces


def generate_latex_tables(L, L_inv, dual_basis, all_traces):
    """
    生成 LaTeX 格式的表格和公式
    """
    latex_content = []
    
    # 迹矩阵表格
    latex_content.append("\\subsection*{迹矩阵 $L$}")
    latex_content.append("\\begin{equation*}")
    latex_content.append("L = \\begin{pmatrix}")
    for i in range(4):
        row = " & ".join([str(L[i, j]) for j in range(4)])
        if i < 3:
            latex_content.append(f"  {row} \\\\")
        else:
            latex_content.append(f"  {row}")
    latex_content.append("\\end{pmatrix}")
    latex_content.append("\\end{equation*}")
    latex_content.append("")
    
    # 逆矩阵表格
    latex_content.append("\\subsection*{逆矩阵 $L^{-1}$}")
    latex_content.append("\\begin{equation*}")
    latex_content.append("L^{-1} = \\begin{pmatrix}")
    for i in range(4):
        row = " & ".join([str(L_inv[i, j]) for j in range(4)])
        if i < 3:
            latex_content.append(f"  {row} \\\\")
        else:
            latex_content.append(f"  {row}")
    latex_content.append("\\end{pmatrix}")
    latex_content.append("\\end{equation*}")
    latex_content.append("")
    
    # 对偶基表格
    latex_content.append("\\subsection*{对偶基 $\\{\\beta_0, \\beta_1, \\beta_2, \\beta_3\\}$}")
    latex_content.append("\\begin{table}[h]")
    latex_content.append("\\centering")
    latex_content.append("\\begin{tabular}{|c|c|c|c|}")
    latex_content.append("\\hline")
    latex_content.append("$j$ & 系数向量 $(c_0, c_1, c_2, c_3)$ & 代数表达式 $\\beta_j$ & 多项式形式 \\\\")
    latex_content.append("\\hline")
    
    for j, coeffs, beta_str in dual_basis:
        coeff_str = f"$({', '.join([str(c) for c in coeffs])})$"
        latex_content.append(f"${j}$ & {coeff_str} & ${beta_str}$ & ${beta_str.replace('^', '^{') + '}' if '^' in beta_str else beta_str}$ \\\\")
    
    latex_content.append("\\hline")
    latex_content.append("\\end{tabular}")
    latex_content.append("\\caption{F₂⁴ 上的对偶基}")
    latex_content.append("\\end{table}")
    latex_content.append("")
    
    # 迹计算结果表格
    latex_content.append("\\subsection*{幂次元素的迹计算结果}")
    latex_content.append("\\begin{table}[h]")
    latex_content.append("\\centering")
    latex_content.append("\\begin{tabular}{|c|c|c|}")
    latex_content.append("\\hline")
    latex_content.append("$k$ & $\\alpha^k$ 的多项式表示 & $\\operatorname{Tr}(\\alpha^k)$ \\\\")
    latex_content.append("\\hline")
    
    for k, poly_expr, trace_val in all_traces:
        latex_content.append(f"${k}$ & ${poly_expr}$ & ${trace_val}$ \\\\")
    
    latex_content.append("\\hline")
    latex_content.append("\\end{tabular}")
    latex_content.append("\\caption{F₂⁴ 中幂次元素的迹}")
    latex_content.append("\\end{table}")
    
    return "\n".join(latex_content)


def main():
    """主函数"""
    print()
    print("#" * 70)
    print("# 专题一：F₂⁴ 迹矩阵与对偶基构造验证")
    print("#" * 70)
    print()
    
    # 步骤 1：构造 F₂⁴
    alpha, modulus = construct_F2_4()
    
    # 附加：计算 α⁰ 到 α⁶ 的迹
    all_traces = compute_all_traces_detailed(modulus)
    
    # 步骤 2：计算迹矩阵
    L = compute_trace_matrix(modulus)
    
    # 步骤 3：求逆矩阵
    L_inv = compute_inverse_matrix(L)
    
    # 步骤 4：提取对偶基
    dual_basis = extract_dual_basis(L_inv)
    
    # 步骤 5：验证
    verify_dual_basis(modulus, dual_basis)
    
    # 生成 LaTeX 表格
    latex_content = generate_latex_tables(L, L_inv, dual_basis, all_traces)
    
    # 保存 LaTeX 内容到文件
    output_file = "实验1：中间步骤.md"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# 实验1：迹矩阵与对偶基构造的中间步骤\n\n")
        f.write("## 1. 迹的详细计算过程（α⁰ 到 α⁶）\n\n")
        
        # 写入所有迹计算步骤
        x = symbols('x')
        powers = []
        current = Poly(1, x, domain=GF(2))
        for i in range(7):
            powers.append(current)
            if i < 6:
                current = (current * Poly(x, x, domain=GF(2))).rem(modulus)
        
        for k, poly_expr, trace_val in all_traces:
            f.write(f"### 计算 Tr(α^{k})\n\n")
            trace_val_detail, steps = compute_trace_detailed(powers[k], modulus)
            for step in steps:
                f.write(step + "\n")
            f.write(f"**结果**：Tr(α^{k}) = {trace_val}\n\n")
            f.write("---\n\n")
        
        f.write("## 2. LaTeX 格式的矩阵和表格\n\n")
        f.write(latex_content)
        f.write("\n\n")
        
        f.write("## 3. Python 验证脚本说明\n\n")
        f.write("本实验使用 `module_a_trace_dual.py` 脚本完成所有计算，主要步骤：\n\n")
        f.write("1. **构造有限域 F₂⁴**：使用本原多项式 p(x) = x⁴ + x + 1\n")
        f.write("2. **计算迹矩阵**：L_{ij} = Tr(αⁱ · α)\n")
        f.write("3. **求逆矩阵**：在 F₂ 上使用高斯-若尔当消元法\n")
        f.write("4. **提取对偶基**：从 L⁻¹ 的列向量构造\n")
        f.write("5. **验证**：检查 Tr(αⁱ · β) = δᵢⱼ\n\n")
        f.write("脚本依赖：`sympy` 库（符号计算）\n\n")
        f.write("运行方式：`python3 module_a_trace_dual.py`\n")
    
    print(f"\n✓ 所有中间步骤已保存到：{output_file}")
    print("✓ LaTeX 表格可直接粘贴到论文中")
    
    # 最终总结
    print("\n" + "=" * 70)
    print("最终结果总结")
    print("=" * 70)
    print()
    print("迹矩阵 L：")
    print(L)
    print()
    print("逆矩阵 L⁻¹：")
    print(L_inv)
    print()
    print("对偶基：")
    for j, coeffs, beta_str in dual_basis:
        print(f"  β_{j} = {beta_str}")
    print()


if __name__ == "__main__":
    main()
