#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验2：F₂³ 子空间格计数与包含关系穷举

任务：
1. 穷举所有1维和2维子空间
2. 计算q-高斯系数并验证
3. 输出子空间基底表示
4. 生成TikZ绘图数据
5. 生成 matplotlib 可视化图片
"""

from itertools import combinations, product
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch


def vector_add(v1, v2):
    """F₂上的向量加法（XOR）"""
    return [(a + b) % 2 for a, b in zip(v1, v2)]


def scalar_mult(scalar, vec):
    """F₂上的标量乘法"""
    return [(scalar * v) % 2 for v in vec]


def is_linearly_independent(vectors):
    """检查向量组是否线性无关"""
    if not vectors:
        return True
    
    # 构建矩阵并计算秩
    matrix = np.array(vectors, dtype=int)
    rank = np.linalg.matrix_rank(matrix % 2)
    return rank == len(vectors)


def generate_all_vectors(dim):
    """生成F₂^dim中的所有向量"""
    from itertools import product
    return [list(v) for v in product(range(2), repeat=dim)]


def generate_1d_subspaces(dim):
    """
    生成所有1维子空间（线）
    每个1维子空间由一个非零向量生成
    """
    all_vectors = generate_all_vectors(dim)
    nonzero_vectors = [v for v in all_vectors if any(v)]
    
    subspaces = []
    seen = set()
    
    for vec in nonzero_vectors:
        # 1维子空间包含：{0, vec}
        subspace = [tuple([0]*dim), tuple(vec)]
        subspace_key = frozenset(subspace)
        
        if subspace_key not in seen:
            seen.add(subspace_key)
            subspaces.append({
                'dimension': 1,
                'basis': [vec],
                'vectors': list(subspace)
            })
    
    return subspaces


def generate_2d_subspaces(dim):
    """
    生成所有2维子空间（面）
    每个2维子空间由两个线性无关的向量生成
    """
    all_vectors = generate_all_vectors(dim)
    nonzero_vectors = [v for v in all_vectors if any(v)]
    
    subspaces = []
    seen = set()
    
    # 遍历所有可能的基向量对
    for v1, v2 in combinations(nonzero_vectors, 2):
        if is_linearly_independent([v1, v2]):
            # 生成子空间的所有向量
            subspace_vectors = set()
            for a in [0, 1]:
                for b in [0, 1]:
                    vec = vector_add(scalar_mult(a, v1), scalar_mult(b, v2))
                    subspace_vectors.add(tuple(vec))
            
            subspace_key = frozenset(subspace_vectors)
            
            if subspace_key not in seen:
                seen.add(subspace_key)
                subspaces.append({
                    'dimension': 2,
                    'basis': [v1, v2],
                    'vectors': list(subspace_vectors)
                })
    
    return subspaces


def q_binomial_coefficient(n, k, q):
    """
    计算q-高斯系数（q-二项式系数）
    
    公式：
    binom{n}{k}_q = (q^n - 1)(q^{n-1} - 1)...(q^{n-k+1} - 1) / [(q^k - 1)(q^{k-1} - 1)...(q - 1)]
    """
    if k < 0 or k > n:
        return 0
    if k == 0 or k == n:
        return 1
    
    numerator = 1
    denominator = 1
    
    for i in range(k):
        numerator *= (q ** (n - i) - 1)
        denominator *= (q ** (k - i) - 1)
    
    return numerator // denominator


def check_inclusion(subspace1, subspace2):
    """检查subspace1是否包含于subspace2"""
    vectors1 = set(subspace1['vectors'])
    vectors2 = set(subspace2['vectors'])
    return vectors1.issubset(vectors2)


def generate_tikz_code(subspaces_1d, subspaces_2d, inclusions):
    """
    生成完整的 TikZ 代码用于 LaTeX 编译
    
    返回：TikZ 代码字符串
    """
    tikz = []
    tikz.append(r"% ============================================")
    tikz.append(r"% F₂³ 子空间格 Hasse 图 - TikZ 代码")
    tikz.append(r"% 直接复制到 LaTeX 文档中使用")
    tikz.append(r"% 需要导入 tikz 包：\usepackage{tikz}")
    tikz.append(r"% ============================================")
    tikz.append(r"")
    tikz.append(r"\begin{tikzpicture}[")
    tikz.append(r"    scale=1.5,")
    tikz.append(r"    node distance=1.2cm and 0.8cm,")
    tikz.append(r"    line/.style={draw, line cap=round, line width=0.8pt},")
    tikz.append(r"    node/.style={")
    tikz.append(r"        circle,")
    tikz.append(r"        minimum size=0.6cm,")
    tikz.append(r"        inner sep=1pt,")
    tikz.append(r"        font=\footnotesize\bfseries")
    tikz.append(r"    }")
    tikz.append(r"]")
    tikz.append(r"")
    tikz.append(r"    % 定义节点样式")
    tikz.append(r"    \tikzstyle{line-node} = [circle, fill=blue!20, draw=blue, minimum size=0.5cm]")
    tikz.append(r"    \tikzstyle{plane-node} = [circle, fill=green!20, draw=green!60!black, minimum size=0.6cm]")
    tikz.append(r"    \tikzstyle{zero-node} = [circle, fill=gray!20, draw=gray, minimum size=0.4cm]")
    tikz.append(r"    \tikzstyle{full-node} = [circle, fill=red!20, draw=red!60!black, minimum size=0.6cm]")
    tikz.append(r"")
    
    # 底层节点：零向量
    tikz.append(r"    % 零子空间 {0}")
    tikz.append(r"    \node[zero-node] (ZERO) at (3.5, 0) {$0$};" "")
    tikz.append(r"")
    
    # 1维子空间（线）- 底层
    tikz.append(r"    % 1维子空间（线）")
    for i, subspace in enumerate(subspaces_1d):
        basis_vec = subspace['basis'][0]
        vec_str = ''.join(map(str, basis_vec))
        x_pos = i * 1.2
        tikz.append(f"    \\node[line-node] (L{i+1}) at ({x_pos:.1f}, 1.5) "
                   f"{{$L_{{{i+1}}}$\\,:\\,({vec_str})}};")
    tikz.append(r"")
    
    # 2维子空间（面）- 上层
    tikz.append(r"    % 2维子空间（面）")
    for i, subspace in enumerate(subspaces_2d):
        basis_vecs = subspace['basis']
        vec_str1 = ''.join(map(str, basis_vecs[0]))
        vec_str2 = ''.join(map(str, basis_vecs[1]))
        x_pos = i * 1.2
        tikz.append(f"    \\node[plane-node] (P{i+1}) at ({x_pos:.1f}, 3.5) "
                   f"{{$P_{{{i+1}}}$\\,:\\,({vec_str1}),({vec_str2})}};")
    tikz.append(r"")
    
    # 顶层节点：全空间
    tikz.append(r"    % 全空间 F₂³")
    tikz.append(r"    \node[full-node] (FULL) at (3.5, 5) {$\mathbb{F}_2^3$};" "")
    tikz.append(r"")
    
    # 连线：零子空间到1维子空间
    tikz.append(r"    % 连线：零子空间 → 1维子空间")
    for i in range(len(subspaces_1d)):
        tikz.append(f"    \draw[line] (ZERO) -- (L{i+1});")
    tikz.append(r"")
    
    # 连线：1维子空间到2维子空间
    tikz.append(r"    % 连线：1维子空间 → 2维子空间")
    for line_idx, plane_idx in inclusions:
        tikz.append(f"    \draw[line] (L{line_idx}) -- (P{plane_idx});")
    tikz.append(r"")
    
    # 连线：2维子空间到全空间
    tikz.append(r"    % 连线：2维子空间 → 全空间")
    for i in range(len(subspaces_2d)):
        tikz.append(f"    \draw[line] (P{i+1}) -- (FULL);")
    tikz.append(r"")
    
    # 添加标签
    tikz.append(r"    % 层标签")
    tikz.append(r"    \node[anchor=south west] at (0, 0) {{$\{0\}$}};" "")
    tikz.append(r"    \node[anchor=south west, blue] at (0, 1.2) {{1维子空间}};" "")
    tikz.append(r"    \node[anchor=south west, green!60!black] at (0, 3.2) {{2维子空间}};" "")
    tikz.append(r"    \node[anchor=south west, red!60!black] at (0, 4.8) {{$\mathbb{F}_2^3$}};" "")
    tikz.append(r"")
    tikz.append(r"\end{tikzpicture}")
    
    return "\n".join(tikz)


def save_tikz_to_file(tikz_code, filename="subspace_lattice_hassee.tex"):
    """保存TikZ代码到文件"""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(tikz_code)
    print(f"✓ TikZ 代码已保存到：{filename}")


def generate_matplotlib_visualization(subspaces_1d, subspaces_2d, inclusions, filename="subspace_lattice_hassee.png"):
    """
    使用 matplotlib 生成子空间格 Hasse 图
    
    参数：
        subspaces_1d: 1维子空间列表
        subspaces_2d: 2维子空间列表
        inclusions: 包含关系列表
        filename: 输出文件名
    """
    print("\n" + "=" * 60)
    print("生成 matplotlib 可视化图片...")
    print("=" * 60)
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图形（增大尺寸和DPI以保证打印清晰）
    fig, ax = plt.subplots(1, 1, figsize=(20, 12))
    
    # 定义节点位置
    node_positions = {}
    
    # 零子空间位置（底部中央）
    node_positions['ZERO'] = (8, 0.5)
    
    # 1维子空间位置（底层）
    for i in range(len(subspaces_1d)):
        node_positions[f'L{i+1}'] = (i * 1.8 + 1, 3.0)
    
    # 2维子空间位置（中层）
    for i in range(len(subspaces_2d)):
        node_positions[f'P{i+1}'] = (i * 1.8 + 1, 6.0)
    
    # 全空间位置（顶部中央）
    node_positions['FULL'] = (8, 9.0)
    
    # 绘制连线
    # 零 → 1维
    for i in range(len(subspaces_1d)):
        x1, y1 = node_positions['ZERO']
        x2, y2 = node_positions[f'L{i+1}']
        ax.plot([x1, x2], [y1, y2], 'b-', linewidth=0.8, alpha=0.6, zorder=1)
    
    # 1维 → 2维
    for line_idx, plane_idx in inclusions:
        x1, y1 = node_positions[f'L{line_idx}']
        x2, y2 = node_positions[f'P{plane_idx}']
        ax.plot([x1, x2], [y1, y2], 'g-', linewidth=0.8, alpha=0.6, zorder=1)
    
    # 2维 → 全空间
    for i in range(len(subspaces_2d)):
        x1, y1 = node_positions[f'P{i+1}']
        x2, y2 = node_positions['FULL']
        ax.plot([x1, x2], [y1, y2], 'r-', linewidth=0.8, alpha=0.6, zorder=1)
    
    # 绘制节点
    # 零子空间
    x, y = node_positions['ZERO']
    circle = plt.Circle((x, y), 0.3, color='gray', alpha=0.5, zorder=2)
    ax.add_patch(circle)
    ax.text(x, y, r'$\{0\}$', ha='center', va='center', fontsize=14, fontweight='bold', zorder=3)
    
    # 1维子空间（蓝色）
    for i, subspace in enumerate(subspaces_1d):
        x, y = node_positions[f'L{i+1}']
        basis_vec = subspace['basis'][0]
        vec_str = ''.join(map(str, basis_vec))
        circle = plt.Circle((x, y), 0.35, color='steelblue', alpha=0.6, zorder=2)
        ax.add_patch(circle)
        ax.text(x, y + 0.8, rf'$L_{{{i+1}}}$', ha='center', va='bottom', fontsize=12, fontweight='bold', zorder=3)
        ax.text(x, y - 0.8, f'({vec_str})', ha='center', va='top', fontsize=11, zorder=3)
    
    # 2维子空间（绿色）
    for i, subspace in enumerate(subspaces_2d):
        x, y = node_positions[f'P{i+1}']
        basis_vecs = subspace['basis']
        vec_str1 = ''.join(map(str, basis_vecs[0]))
        vec_str2 = ''.join(map(str, basis_vecs[1]))
        circle = plt.Circle((x, y), 0.4, color='forestgreen', alpha=0.6, zorder=2)
        ax.add_patch(circle)
        ax.text(x, y + 0.9, rf'$P_{{{i+1}}}$', ha='center', va='bottom', fontsize=12, fontweight='bold', zorder=3)
        ax.text(x, y - 0.9, f'({vec_str1})\n({vec_str2})', ha='center', va='top', fontsize=10, zorder=3)
    
    # 全空间
    x, y = node_positions['FULL']
    circle = plt.Circle((x, y), 0.45, color='crimson', alpha=0.6, zorder=2)
    ax.add_patch(circle)
    ax.text(x, y, r'$\mathbb{F}_2^3$', ha='center', va='center', fontsize=14, fontweight='bold', zorder=3)
    
    # 添加层级标签
    ax.text(0.3, 0.5, r'$\{0\}$', ha='center', va='center', fontsize=13, fontweight='bold', color='gray')
    ax.text(0.3, 3.0, '1维子空间\n(线)', ha='center', va='center', fontsize=11, fontweight='bold', color='steelblue')
    ax.text(0.3, 6.0, '2维子空间\n(面)', ha='center', va='center', fontsize=11, fontweight='bold', color='forestgreen')
    ax.text(0.3, 9.0, r'$\mathbb{F}_2^3$', ha='center', va='center', fontsize=12, fontweight='bold', color='crimson')
    
    # 统计信息和说明放在图下方，图例放在标题下方
    # 不在图中画角落注释，全部移到上下方

    # 设置坐标轴
    ax.set_xlim(-0.5, 16)
    ax.set_ylim(-1.0, 10.5)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # 标题
    ax.set_title(r'$\mathbb{F}_2^3$ 子空间格 Hasse 图', fontsize=16, fontweight='bold', pad=20)
    
    # 图例放在标题正下方（图内顶部居中）
    legend_elements = [
        mpatches.Patch(facecolor='gray', alpha=0.5, label=r'零子空间 $\{0\}$'),
        mpatches.Patch(facecolor='steelblue', alpha=0.6, label=r'1维子空间（线）'),
        mpatches.Patch(facecolor='forestgreen', alpha=0.6, label=r'2维子空间（面）'),
        mpatches.Patch(facecolor='crimson', alpha=0.6, label=r'全空间 $\mathbb{F}_2^3$'),
    ]
    ax.legend(handles=legend_elements, loc='upper center', fontsize=11,
              ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.98))
    
    # 统计信息 + 说明 合并放在图下方
    bottom_text = (r'统计：1维子空间 ${}$ 个，2维子空间 ${}$ 个，包含关系 ${}$ 对'.format(
                      len(subspaces_1d), len(subspaces_2d), len(inclusions))
                  + '\n'
                  + r'说明：节点间连线表示包含关系；每条"线"包含在3个"面"中，每个"面"包含3条"线"')
    ax.text(8, -0.8, bottom_text, ha='center', va='top', fontsize=10, color='gray')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"✓ 可视化图片已保存到：{filename}")
    
    return filename


def main():
    """主函数"""
    dim = 3
    q = 2
    
    print("=" * 80)
    print("实验2：F₂³ 子空间格计数与包含关系穷举")
    print("=" * 80)
    print()
    
    # 生成所有子空间
    print("1. 穷举所有子空间")
    print("-" * 80)
    
    subspaces_1d = generate_1d_subspaces(dim)
    subspaces_2d = generate_2d_subspaces(dim)
    
    print(f"\nF₂^{dim} 的子空间：")
    print(f"  1维子空间（线）：{len(subspaces_1d)} 个")
    print(f"  2维子空间（面）：{len(subspaces_2d)} 个")
    print()
    
    # 计算q-高斯系数
    print("2. q-高斯系数计算")
    print("-" * 80)
    
    q_binom_3_1 = q_binomial_coefficient(3, 1, q)
    q_binom_3_2 = q_binomial_coefficient(3, 2, q)
    
    print(f"\nq-高斯系数（q={q}）：")
    print(f"  binom{{3}}{{1}}_{q} = {q_binom_3_1}")
    print(f"  binom{{3}}{{2}}_{q} = {q_binom_3_2}")
    print()
    
    # 验证
    print("3. 数量验证")
    print("-" * 80)
    
    if len(subspaces_1d) == q_binom_3_1:
        print(f"  ✓ 1维子空间数量验证通过：{len(subspaces_1d)} = binom{{3}}{{1}}_{q}")
    else:
        print(f"  ✗ 1维子空间数量验证失败：{len(subspaces_1d)} ≠ binom{{3}}{{1}}_{q}")
    
    if len(subspaces_2d) == q_binom_3_2:
        print(f"  ✓ 2维子空间数量验证通过：{len(subspaces_2d)} = binom{{3}}{{2}}_{q}")
    else:
        print(f"  ✗ 2维子空间数量验证失败：{len(subspaces_2d)} ≠ binom{{3}}{{2}}_{q}")
    
    print()
    
    # 输出1维子空间
    print("4. 1维子空间（线）详细列表")
    print("-" * 80)
    
    for i, subspace in enumerate(subspaces_1d, 1):
        basis_vec = subspace['basis'][0]
        print(f"\nL{i}: 由向量 {basis_vec} 生成")
        print(f"  子空间向量：{subspace['vectors']}")
    
    print()
    
    # 输出2维子空间
    print("5. 2维子空间（面）详细列表")
    print("-" * 80)
    
    for i, subspace in enumerate(subspaces_2d, 1):
        basis_vecs = subspace['basis']
        print(f"\nP{i}: 由向量 {basis_vecs[0]} 和 {basis_vecs[1]} 生成")
        print(f"  子空间向量：{subspace['vectors']}")
    
    print()
    
    # 包含关系
    print("6. 包含关系（线⊂面）")
    print("-" * 80)
    
    inclusions = []
    for line in subspaces_1d:
        for plane in subspaces_2d:
            if check_inclusion(line, plane):
                line_idx = subspaces_1d.index(line) + 1
                plane_idx = subspaces_2d.index(plane) + 1
                inclusions.append((line_idx, plane_idx))
                print(f"  L{line_idx} ⊂ P{plane_idx}")
    
    print(f"\n总包含关系数：{len(inclusions)}")
    print()
    
    # 生成TikZ数据
    print("7. TikZ 绘图数据")
    print("-" * 80)
    
    print("\n% TikZ 子空间格数据")
    print("\\begin{tikzpicture}[scale=1.2]")
    print("  % 1维子空间（线）- 底层")
    for i, subspace in enumerate(subspaces_1d, 1):
        basis_vec = subspace['basis'][0]
        vec_str = ''.join(map(str, basis_vec))
        print(f"  \\node (L{i}) at ({i-1}, 0) {{L_{i}: ({vec_str})}};")
    
    print("\n  % 2维子空间（面）- 上层")
    for i, subspace in enumerate(subspaces_2d, 1):
        basis_vecs = subspace['basis']
        vec_str1 = ''.join(map(str, basis_vecs[0]))
        vec_str2 = ''.join(map(str, basis_vecs[1]))
        print(f"  \\node (P{i}) at ({i-1}, 2) {{P_{i}: ({vec_str1}), ({vec_str2})}};")
    
    print("\n  % 包含关系连线")
    for line_idx, plane_idx in inclusions:
        print(f"  \\draw (L{line_idx}) -- (P{plane_idx});")
    
    print("\\end{tikzpicture}")
    print()
    
    # q-高斯系数对比表
    print("8. q-高斯系数对比表")
    print("-" * 80)
    
    print("\n| k | q-高斯系数 binom{3}{k}_2 | 实际数量 | 验证 |")
    print("|---|---------------------------|---------|------|")
    print(f"| 1 | {q_binom_3_1} | {len(subspaces_1d)} | {'✓' if len(subspaces_1d) == q_binom_3_1 else '✗'} |")
    print(f"| 2 | {q_binom_3_2} | {len(subspaces_2d)} | {'✓' if len(subspaces_2d) == q_binom_3_2 else '✗'} |")
    
    print()
    print("=" * 80)
    print("实验2完成")
    print("=" * 80)
    
    # ========== 新增：生成可视化文件 ==========
    print()
    print("=" * 60)
    print("生成可视化文件...")
    print("=" * 60)
    
    # 生成完整的TikZ代码
    tikz_code = generate_tikz_code(subspaces_1d, subspaces_2d, inclusions)
    
    # 保存TikZ代码到文件
    tikz_filename = "subspace_lattice_hassee.tex"
    save_tikz_to_file(tikz_code, tikz_filename)
    
    # 生成matplotlib图片
    png_filename = "subspace_lattice_hassee.png"
    generate_matplotlib_visualization(subspaces_1d, subspaces_2d, inclusions, png_filename)
    
    print()
    print("=" * 60)
    print("生成文件列表：")
    print("=" * 60)
    print(f"  1. {tikz_filename}  - TikZ代码（用于LaTeX论文）")
    print(f"  2. {png_filename}   - PNG图片（可直接用于论文）")
    print()
    print("✓ 所有可视化文件已生成！")


if __name__ == "__main__":
    main()
