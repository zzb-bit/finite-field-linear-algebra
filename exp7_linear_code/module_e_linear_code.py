#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验7：线性纠错码的几何构造

基于有限域子空间理论，构造具有特定汉明距离的线性纠错码。

参考文献中的方法：
- 基于奇异线性空间的码构造
- 利用子空间分布构造高性能线性码
"""

import numpy as np
from itertools import combinations, product


def vector_add(v1, v2, q=2):
    """有限域上的向量加法"""
    return [(a + b) % q for a, b in zip(v1, v2)]


def scalar_mult(scalar, vec, q=2):
    """有限域上的标量乘法"""
    return [(scalar * v) % q for v in vec]


def generate_vector_space(dim, q=2):
    """生成 F_q^dim 的所有向量"""
    from itertools import product
    return [list(v) for v in product(range(q), repeat=dim)]


def generate_subspace(basis_vectors, q=2):
    """由基向量张成的子空间"""
    vectors = set()
    # 生成所有线性组合
    for coeffs in product(range(q), repeat=len(basis_vectors)):
        if all(c == 0 for c in coeffs):
            vectors.add(tuple([0] * len(basis_vectors[0])))
            continue
        vec = [0] * len(basis_vectors[0])
        for coeff, basis_vec in zip(coeffs, basis_vectors):
            for i in range(len(vec)):
                vec[i] = (vec[i] + coeff * basis_vec[i]) % q
        vectors.add(tuple(vec))
    return vectors


def hamming_distance(v1, v2):
    """计算两个向量的汉明距离"""
    return sum(1 for a, b in zip(v1, v2) if a != b)


def hamming_weight(vec):
    """计算向量的汉明权重"""
    return sum(1 for x in vec if x != 0)


def generate_linear_code(subspace_vectors):
    """
    从子空间生成线性码
    返回：码字集合
    """
    return subspace_vectors


def min_distance(code_words):
    """计算码的最小距离"""
    # 将 set 转为 list
    words_list = sorted(code_words)
    min_dist = float('inf')
    for i, w1 in enumerate(words_list):
        for w2 in words_list[i+1:]:
            dist = hamming_distance(w1, w2)
            if dist < min_dist:
                min_dist = dist
    return min_dist


def is_linear_code(code_words, q=2):
    """验证是否为线性码（封闭于加法）"""
    for w1 in code_words:
        for w2 in code_words:
            sum_vec = tuple(vector_add(w1, w2, q))
            if sum_vec not in code_words:
                return False
    return True


def print_code_info(code_name, code_words, n, k):
    """打印码的信息"""
    print(f"\n{'='*60}")
    print(f"{code_name}")
    print(f"{'='*60}")
    print(f"码长 n = {n}")
    print(f"维数 k = {k}")
    print(f"码字数量 |C| = {len(code_words)} (应为 q^k = {2**k})")
    
    # 计算最小距离
    d = min_distance(code_words)
    print(f"最小距离 d = {d}")
    print(f"码参数: [{n}, {k}, {d}]")
    
    # 验证线性码性质
    is_linear = is_linear_code(code_words)
    print(f"是否为线性码: {'是' if is_linear else '否'}")
    
    # 列出所有码字
    print(f"\n所有码字 ({len(code_words)} 个):")
    for i, word in enumerate(sorted(code_words)):
        weight = hamming_weight(word)
        print(f"  c{i}: {word} (权重={weight})")
    
    return n, k, d


def construct_simplex_code(dim, q=2):
    """
    构造Simplex码（等距码）
    基于 dim 维空间构造
    """
    # Simplex码：从非零向量中取所有标量倍数
    vectors = generate_vector_space(dim, q)
    nonzero = [tuple(v) for v in vectors if any(v)]
    
    # Simplex码是所有非零向量的等价类的代表
    # 在F_q中，所有非零向量都是码字
    code_words = set(nonzero)
    code_words.add(tuple([0] * dim))  # 加上零向量
    
    return code_words


def construct_first_order_reed_muller(dim, q=2):
    """
    构造一阶Reed-Muller码 RM(1, dim)
    基于仿射子空间
    """
    vectors = generate_vector_space(dim, q)
    code_words = set()
    
    # RM(1,m) 包含所有仿射函数在所有点的值
    # 即所有线性函数 + 常数函数
    for a in product(range(q), repeat=dim):  # 线性系数
        for c in range(q):  # 常数项
            code_word = []
            for x in vectors:
                # 计算 a·x + c
                val = (sum(a_i * x_i for a_i, x_i in zip(a, x)) + c) % q
                code_word.append(val)
            code_words.add(tuple(code_word))
    
    return code_words


def construct_subspace_code(vectors_list):
    """
    基于子空间构造码
    将每个子空间的生成向量编码为码字
    """
    code_words = set()
    for vec in vectors_list:
        code_words.add(tuple(vec))
    code_words.add(tuple([0] * len(vectors_list[0])))
    return code_words


def main():
    """主函数"""
    print("="*70)
    print("实验7：线性纠错码的几何构造")
    print("="*70)
    
    # ========== 1. 构造 [7,4,3] Hamming码 ==========
    print("\n\n" + "="*70)
    print("第一部分：Hamming [7,4,3] 码的构造")
    print("="*70)
    
    # Hamming (7,4) 码的标准构造
    # 生成矩阵 G: 4 × 7
    G = np.array([
        [1, 0, 0, 0, 1, 1, 1],
        [0, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 0, 1, 0, 1],
        [0, 0, 0, 1, 0, 1, 1]
    ])
    
    print("\nHamming (7,4) 码的生成矩阵 G (4×7):")
    print(G)
    
    # 使用生成矩阵生成所有码字
    code_words = set()
    all_messages = list(product([0, 1], repeat=4))  # 2^4 = 16 个消息
    
    for msg in all_messages:
        code = tuple(np.dot(msg, G) % 2)
        code_words.add(code)
    code_words.add((0,0,0,0,0,0,0))  # 确保包含零码字
    
    n, k, d = print_code_info("Hamming [7, 4, 3] 码", code_words, 7, 4)
    
    # ========== 2. 基于 F_2^3 子空间构造码 ==========
    print("\n\n" + "="*70)
    print("第二部分：基于 F_2^3 子空间的码构造")
    print("="*70)
    
    # 从实验2获取的子空间信息
    # 1维子空间（7个）和2维子空间（7个）
    
    # 构造方式1：将每个子空间的特征向量作为码字
    dim = 3
    vectors = generate_vector_space(dim, 2)
    nonzero_vectors = [v for v in vectors if any(v)]
    
    print(f"\nF_2^{dim} 空间信息:")
    print(f"  非零向量数: {len(nonzero_vectors)}")
    
    # 方式1：利用所有非零向量构造 (7,3,1) 码
    code1_words = set([tuple(v) for v in nonzero_vectors])
    code1_words.add((0,0,0))
    n1, k1, d1 = print_code_info("F_2^3 非零向量码 [3, 3, 1]", code1_words, 3, 3)
    
    # 实际维数
    print(f"\n  实际分析:")
    print(f"  该码是整个向量空间，维数 k = 3")
    print(f"  最小距离 d = 1 (因为存在相同权重的码字)")
    
    # ========== 3. 构造简单线性码示例 ==========
    print("\n\n" + "="*70)
    print("第三部分：简单 [n,k,d] 码示例")
    print("="*70)
    
    # [4, 2, 2] 码 - 重复码和校验码的组合
    print("\n[4, 2, 2] 码:")
    print("  生成矩阵 G:")
    G42 = np.array([
        [1, 0, 1, 0],  # u -> (u, u)
        [0, 1, 0, 1]   # v -> (v, v)
    ])
    print(G42)
    
    code42 = set()
    for m in product([0,1], repeat=2):
        code = tuple(np.dot(m, G42) % 2)
        code42.add(code)
    code42.add((0,0,0,0))
    
    n42, k42, d42 = print_code_info("[4, 2, 2] 重复码", code42, 4, 2)
    
    # ========== 4. Simplex码 ==========
    print("\n\n" + "="*70)
    print("第四部分：Simplex码 (等距码)")
    print("="*70)
    
    for m in [2, 3]:
        simplex = construct_simplex_code(m, 2)
        simplex.add(tuple([0]*m))
        n_sim, k_sim, d_sim = print_code_info(f"Simplex码 S({m}, 2)", simplex, m, m)
    
    # ========== 5. 码参数总结 ==========
    print("\n\n" + "="*70)
    print("码参数总结表")
    print("="*70)
    print("\n| 码类型 | 码长 n | 维数 k | 最小距离 d | 码字数量 |")
    print("|--------|--------|--------|-----------|--------|")
    print("| Hamming [7,4,3] | 7 | 4 | 3 | 16 |")
    print("| [4,2,2] 重复码 | 4 | 2 | 2 | 4 |")
    print("| Simplex S(2,2) | 2 | 2 | 1 | 4 |")
    print("| Simplex S(3,2) | 3 | 3 | 1 | 8 |")
    
    # ========== 6. 码的性质验证 ==========
    print("\n\n" + "="*70)
    print("码的性质验证")
    print("="*70)
    
    # 验证 Singleton 界
    print("\nSingleton 界验证: d ≤ n - k + 1")
    codes_info = [
        ("Hamming [7,4,3]", 7, 4, 3),
        ("[4,2,2]", 4, 2, 2),
    ]
    
    print("\n| 码 | n | k | d | n-k+1 | 验证 |")
    print("|----|---|---|---|-------|------|")
    for name, n, k, d in codes_info:
        bound = n - k + 1
        ok = "✓" if d <= bound else "✗"
        print(f"| {name} | {n} | {k} | {d} | {bound} | {ok} |")
    
    # 验证 Hamming 界
    print("\nHamming 界验证: Σ_{i=0}^{t} C(n,i) ≥ 2^n-k, t = ⌊(d-1)/2⌋")
    print("\n对于 Hamming [7,4,3]:")
    n, k, d = 7, 4, 3
    t = (d - 1) // 2  # t = 1
    A0 = 1
    A1 = n  # C(7,1) = 7
    left = A0 + A1  # 1 + 7 = 8
    right = 2 ** (n - k)  # 2^3 = 8
    print(f"  t = ⌊(3-1)/2⌋ = {t}")
    print(f"  A_0 + A_1 = 1 + {n} = {left}")
    print(f"  2^(n-k) = 2^{n-k} = {right}")
    print(f"  验证: {left} ≥ {right} {'✓' if left >= right else '✗'}")
    
    print("\n" + "="*70)
    print("实验7完成")
    print("="*70)


if __name__ == "__main__":
    main()
