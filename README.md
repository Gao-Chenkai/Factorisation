# 因式分解 (Factorisation)

一个支持多变量的多项式因式分解 Python 实现,移植自 [GetAns](https://github.com/Gao-Chenkai/GetAns) 笔者本人的 watchOS 计算器项目。算法基于精确有理数运算,所有根与因子都使用分数精确表示,无浮点误差。

## 特性

- **精确计算**:基于自定义 `Frac` 有理数,所有中间结果精确,无浮点误差
- **多变量支持**:支持单变量、双变量及多变量多项式
- **8 种分解策略**:
  1. 提取公因数 / 提取公因式
  2. 完全平方公式 `(A ± B)²`
  3. 平方差公式 `A² - B²`
  4. 立方和 / 立方差 `(A ± B)³`
  5. 十字相乘法
  6. 主元法
  7. 分组分解法
  8. 有理根定理 + 综合除法(暴力回退)
- **完整步骤输出**:每一步都有中文说明,适合教学场景

## 安装

无需第三方依赖,仅需 Python 3.10+。

```bash
git clone https://github.com/your-username/factorisation.git
cd factorisation
```

## 用法

### 命令行直接运行

```bash
python3 factorisation.py
```

默认会演示 8 个常见多项式的因式分解过程。

### 作为模块调用

```python
from factorisation import factorize_string, parse_polynomial

# 快速使用
factors, steps = factorize_string("x^2-5x+6")
print("结果:", " × ".join(factors))   # (x-2) × (x-3)
for s in steps:
    print(s)

# 获取多变量多项式对象
poly = parse_polynomial("xy+3x+2y+6")
factors, _ = poly.factorize_with_steps()
```

### 仅获取因子(不打印步骤)

```python
from factorisation import factorize_string

print(factorize_string("a^2-b^2")[0])   # ['(a+b)(a-b)']
print(factorize_string("x^3-6x^2+11x-6")[0])   # ['(x-1)', '(x-2)', '(x-3)']
```

## 示例

| 输入 | 输出 |
| --- | --- |
| `x^2-5x+6` | `(x-2) × (x-3)` |
| `x^2+2x+1` | `(x+1) × (x+1)` |
| `a^2-b^2` | `(a+b)(a-b)` |
| `2x^2+4x+2` | `2 × (x+1) × (x+1)` |
| `x^3-6x^2+11x-6` | `(x-1) × (x-2) × (x-3)` |

支持的输入语法:
- 系数:整数(`3`)、分数(`3/2`)、带符号(`-2x`、`+x`)
- 变量:单个字母(`x`、`a`);多变量直接拼接(`xy`、`ab`)
- 指数:`x^2`、`x^10`,或 `x^(n)` 形式

## 限制

- 仅在实数 / 有理数范围内分解
- 主元法在多变量情况下会优先于分组分解尝试(与原 Swift 实现一致)
- 对 `x^4-y^4`、`a^3+b^3` 这类需要识别高次项结构的输入,当前版本不会主动分解

## 项目结构

```
因式分解/
├── factorisation.py   # 主算法实现
├── LICENSE            # MIT 协议全文
└── README.md          # 本文件
```

## 协议

本项目基于 [MIT License](LICENSE) 开源。

## 致谢

算法移植自 Gao-Chenkai 的 [GetAns](https://github.com/Gao-Chenkai/GetAns) watchOS 计算器项目。
