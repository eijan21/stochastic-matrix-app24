import tkinter as tk
from tkinter import messagebox, scrolledtext
from fractions import Fraction
import numpy as np
import sympy as sp

import ctypes
ctypes.windll.shcore.SetProcessDpiAwareness(1)

# ------------------ Appearance ------------------
BG_COLOR = "#f5f6f7"
ACCENT_COLOR = "#2c3e50"
BTN_COLOR = "#3498db"
TEXT_COLOR = "#333333"

# Fonts (clarity)
TITLE_FONT  = ("Segoe UI", 24, "bold")
LABEL_FONT  = ("Segoe UI", 18)
ENTRY_FONT  = ("Consolas", 18)
OUTPUT_FONT = ("Consolas", 18)

# ------------------ Utility Functions ------------------
def sympy_to_i(text):
    return text.replace("I", "i")

def pretty_matrix(M):
    str_rows = [[str(x) for x in row] for row in M]
    col_widths = []
    for c in range(len(M[0])):
        col_widths.append(max(len(str_rows[r][c]) for r in range(len(M))))
    aligned_rows = []
    for r in range(len(M)):
        row_str = "   ".join(str_rows[r][c].rjust(col_widths[c]) for c in range(len(M[0])))
        aligned_rows.append(row_str)
    max_len = max(len(row) for row in aligned_rows)
    final = []
    for r, row in enumerate(aligned_rows):
        padded = row.ljust(max_len)
        if r == 0:
            final.append(f"⎡ {padded} ⎤")
        elif r == len(M) - 1:
            final.append(f"⎣ {padded} ⎦")
        else:
            final.append(f"⎢ {padded} ⎥")
    return "\n".join(final)

def pretty_sympy_matrix(M):
    str_rows = [[str(el) for el in row] for row in M.tolist()]
    col_widths = [max(len(str_rows[r][c]) for r in range(len(str_rows))) + 2 for c in range(len(str_rows[0]))]
    lines = []
    for i, row in enumerate(str_rows):
        row_str = " ".join([str(row[j]).rjust(col_widths[j]) for j in range(len(row))])
        if i == 0: lines.append(f"⎡ {row_str} ⎤")
        elif i == len(str_rows) - 1: lines.append(f"⎣ {row_str} ⎦")
        else: lines.append(f"⎢ {row_str} ⎥")
    return "\n".join(lines)

def validate_stochastic_matrix(A):
    size = len(A)

    for i in range(size):
        row_sum = Fraction(0)

        for j in range(size):
            val = A[i][j]

            # 1. Non-negative entries
            if val < 0:
                raise ValueError(
                    f"Matrix is not stochastic: entry A[{i+1},{j+1}] is negative."
                )

            row_sum += val

        # 2. Row sum equals 1
        if row_sum != 1:
            raise ValueError(
                f"Matrix is not stochastic: row {i+1} sums to {row_sum}, not 1."
            )

def is_proportional(v, v1):
    return sp.Matrix.hstack(v, v1).rank() == 1

def is_regular(A, max_power=10):
    size = len(A)
    M = sp.Matrix(A)

    for k in range(1, max_power + 1):
        Mk = M ** k
        if all(Mk[i, j] > 0 for i in range(size) for j in range(size)):
            return True
    return False

# ------------------ 2x2 Functions ------------------
def stationary_distribution_formula(a12, a21):
    X = Fraction(a21, a12 + a21)
    Y = Fraction(a12, a12 + a21)
    return np.array([X,Y])

def matrix_power_formula(A, n):
    a12 = A[0][1]
    a21 = A[1][0]
    detA = A[0][0]*A[1][1] - A[0][1]*A[1][0]
    X = Fraction(a21, a12 + a21)
    Y = Fraction(a12, a12 + a21)
    An_11 = X + Y*(detA)**n
    An_12 = Y*(1 - (detA)**n)
    An_21 = X*(1 - (detA)**n)
    An_22 = Y + X*(detA)**n
    return [[An_11, An_12],[An_21, An_22]]

# ------------------ 3x3 Functions ------------------
def stationary_distribution_3x3(A):
    a11,a12 = A[0][0],A[0][1]
    a21,a22 = A[1][0],A[1][1]
    a31,a32 = A[2][0],A[2][1]
    denominator = (1 + a32 - a22)*(1 + a31 - a11) - (a12 - a32)*(a21 - a31)
    α = (a31*(1 - a22) + a32*a21)/denominator
    β = (a32*(1 - a11) + a31*a12)/denominator
    δ = (1 - a11 - a22*(1 - a11) - a21*a12)/denominator
    return np.array([α, β, δ])

def b1_3x3(a11,a12,a21,a22,a31,a32):
    return sp.sqrt(
        a11*(a11 - 2*a22 - 2*a31 + 2*a32)
        + a22*(a22 + 2*a31 - 2*a32)
        + a31*(a31 + 2*a32 - 4*a12)
        + a32*(a32 - 4*a21)
        + 4*a12*a21
    )

def lambdas_3x3(a11,a12,a21,a22,a31,a32,b1):
    λ1 = (a11 + a22 - a31 - a32 - b1)/2
    λ2 = (a11 + a22 - a31 - a32 + b1)/2
    return sp.simplify(λ1), sp.simplify(λ2)

def p_values_3x3(a11,a12,a21,a22,a31,a32,b1):
    D = a12*a31**2 - a21*a32**2 - a31*a32*(a11-a22)

    p1 = (-a31*(a12*(1-a31)-a32*(1-a11+a12))
          -a32*(a12*a21+a22*(1-a11)-a32*(1-a11))
          -(a32*(1-a11)+a12*a31)*(a31-a22-a11+a32+b1)/2)/D

    p2 = (a31*(a12*a21+a11*(1-a22)-a31*(1-a22))
          +a32*(a21*(1-a32)-a31*(1+a21-a22))
          +(a31*(1-a22)+a21*a32)*(a31-a22-a11+a32+b1)/2)/D

    p3 = (-a31*(a12*(1-a31)-a32*(1-a11+a12))
          -a32*(a12*a21+a22*(1-a11)-a32*(1-a11))
          +(a32*(1-a11)+a12*a31)*(a11+a22-a31-a32+b1)/2)/D

    p4 = (a31*(a12*a21+a11*(1-a22)-a31*(1-a22))
          +a32*(a21*(1-a32)-a31*(1+a21-a22))
          -(a31*(1-a22)+a21*a32)*(a11+a22-a31-a32+b1)/2)/D

    return map(sp.simplify,(p1,p2,p3,p4))

def c_values_3x3(a11,a12,a21,a22,a31,a32,b1):
    D = 2*b1*(1 - a11*(1-a22) - a21*(a12-a32)
              - a22*(1+a31) + a31*(1+a12) + a32*(1-a11))

    c1 = (-a31*(-a11+a22*(1+a11-a22)+b1*(1-a22)
                +a31*(1+2*a12-a22)-2*a12*a21)
          -a32*(a21*(b1+a11+a22-a32-2)
                -a31*(2*a11-a21-a22-1)))/D

    c2 = (a31*(-a11+a22*(1+a11-a22)+b1*(a22-1)
               +a31*(1+2*a12-a22)-2*a12*a21)
          +a32*(a21*(-b1+a11+a22-a32-2)
                -a31*(2*a11-a21-a22-1)))/D

    c3 = (-a31*(a12*(b1+a22+a11-a31-2)
                -a32*(2*a22-a12-a11-1))
          -a32*(-a22+a11*(1+a22-a11)
                +b1*(1-a11)+a32*(1+2*a21-a11)
                -2*a12*a21))/D

    c4 = (a31*(a12*(-b1+a22+a11-a31-2)
               -a32*(2*a22-a12-a11-1))
          +a32*(-a22+a11*(1+a22-a11)
                +b1*(a11-1)+a32*(1+2*a21-a11)
                -2*a12*a21))/D

    c5 = (a31*(a11*(a12+a22-a32-1)
               +a12*(a22+a32-2*a21-2))
          +a31*(a22*(1-a22)+a31*(1+a12-a22)
                +b1*(1+a12-a22))
          +a11*a32*(1-a11-a32)
          +a32*(a21*(a11-2*a12+a31)
                +a22*(a11+a21-a31-1)+a32*(1+a21)
                +b1*(1-a11+a21)-2*(a21-a31)))/D

    c6 = (-a31*(a11*(a12+a22-a32-1)
                +a12*(a22+a32-2*a21-2))
          -a31*(a22*(1-a22)+a31*(1+a12-a22)
                +b1*(a22-a12-1))
          -a11*a32*(1-a11-a32)
          -a32*(a21*(a11-2*a12+a31)
                +a22*(a11+a21-a31-1)+a32*(1+a21)
                +b1*(a11-a21-1)-2*(a21-a31)))/D

    return map(sp.simplify,(c1,c2,c3,c4,c5,c6))

def matrix_power_formula_3x3_explicit(n,α,β,δ,λ1,λ2,p1,p2,p3,p4,c1,c2,c3,c4,c5,c6):
    return sp.simplify(sp.Matrix([
        [α+c1*p1*λ1**n+c2*p3*λ2**n, β+c3*p1*λ1**n+c4*p3*λ2**n, δ+c5*p1*λ1**n+c6*p3*λ2**n],
        [α+c1*p2*λ1**n+c2*p4*λ2**n, β+c3*p2*λ1**n+c4*p4*λ2**n, δ+c5*p2*λ1**n+c6*p4*λ2**n],
        [α+c1*λ1**n+c2*λ2**n,      β+c3*λ1**n+c4*λ2**n,      δ+c5*λ1**n+c6*λ2**n]
    ]))

# --- Stationary distribution for 4x4 (using given formula) ---
def stationary_distribution_4x4(A):
    a11, a12, a13, a14 = A[0]
    a21, a22, a23, a24 = A[1]
    a31, a32, a33, a34 = A[2]
    a41, a42, a43, a44 = A[3]
    # α
    numerator_alpha = (
        a41*(1 - a22 - a33*(1 - a22) - a23*a32)
        + a42*(a21*(1 - a33) + a23*a31)
        + a43*(a31*(1 - a22) + a21*a32)
    )
    denominator_alpha = (
        ((1 - a11 + a41)*(1 - a22 + a42) - (a12 - a42)*(a21 - a41))*(1 - a33 + a43)
        - ((1 - a11 + a41)*(a32 - a42) + (a12 - a42)*(a31 - a41))*(a23 - a43)
        - ((a21 - a41)*(a32 - a42) + (1 - a22 + a42)*(a31 - a41))*(a13 - a43)
    )
    alpha = numerator_alpha / denominator_alpha
    # β
    numerator_beta = (
        a41*(a12*(1 - a33) + a13*a32)
        + a42*(1 - a11 - a33*(1 - a11) - a13*a31)
        + a43*(a32*(1 - a11) + a12*a31)
    )
    beta = numerator_beta / denominator_alpha
    # δ
    numerator_delta = (
        a41*(a13*(1 - a22) + a12*a23)
        + a42*(a23*(1 - a11) + a13*a21)
        + a43*(1 - a11 - a22*(1 - a11) - a12*a21)
    )
    delta = numerator_delta / denominator_alpha
    # γ
    numerator_gamma = (
        1 - a22 - a11*(1 - a22 - a33) - a12*(a21*(1 - a33) + a23*a31)
        - a13*(a31*(1 - a22) + a21*a32) - a23*a32*(1 - a11)
        - a33*(1 - a22*(1 - a11))
    )
    gamma = numerator_gamma / denominator_alpha
    return np.array([alpha, beta, delta, gamma])

# --- Diagonalization of 4x4 (new) ---
def diagonalize_matrix_4x4(A):
    """
    Returns: P, D, P_inv, metadata
    P: 4x4 sympy Matrix with first column = [1,1,1,1]^T
    D: diag(1, lambda1, lambda2, lambda3)
    P_inv: inverse of P
    metadata: dict containing p_values, c_values, alpha/beta/delta/gamma, lambda_values
    """
    # Ensure sympy Matrix of rationals
    A_sym = sp.Matrix([[sp.Rational(a) for a in row] for row in A])
    # Diagonalization requires full rank
    if A_sym.rank() < 4:
        raise ValueError(
            "Matrix is singular; diagonalization is impossible."
        )

    # Compute eigenvects
    eigen_data = A_sym.eigenvects()

    eig_pairs = []
    for val, mult, vects in eigen_data:
        for v in vects:
            eig_pairs.append((sp.simplify(val), sp.Matrix(v)))

    # First eigenvector: ones (for row-stochastic A)
    v1 = sp.Matrix([1, 1, 1, 1])

    # Build remaining list excluding eigenvectors proportional to v1
    remaining = []
    for lam, v in eig_pairs:
        # check if v is proportional to v1

        if not is_proportional(sp.Matrix(v), v1):
            remaining.append((sp.simplify(lam), sp.Matrix(v)))

    # If not enough, add from eig_pairs (avoid duplicates)
    if len(remaining) < 3:
        for lam, v in eig_pairs:
            if len(remaining) >= 3:
                break
            if not any(sp.Matrix(v).equals(r[1]) for r in remaining):
                # avoid proportional to v1

                if not is_proportional(sp.Matrix(v), v1):
                    remaining.append((sp.simplify(lam), sp.Matrix(v)))

    # Numeric fallback to find independent eigenvectors if still short
    if len(remaining) < 3:
        numeric_eigs = A_sym.evalf().eigenvects()
        for val, mult, vects in numeric_eigs:
            for v in vects:
                if len(remaining) >= 3:
                    break
                v_rat = sp.Matrix([sp.nsimplify(x) for x in v])
                # avoid proportional to v1

                if not is_proportional(v_rat, v1):
                    remaining.append((sp.nsimplify(val), v_rat))
            if len(remaining) >= 3:
                break

    if len(remaining) < 3:
        raise ValueError("Could not find 3 independent eigenvectors to build P (matrix may not be diagonalizable).")

    # sort by numeric magnitude descending to mimic 3x3 behavior
    def numeric_key(pair):
        lam = pair[0]
        try:
            return float(sp.Abs(sp.N(lam)))
        except Exception:
            return float(abs(complex(sp.N(lam))))

    remaining_sorted = sorted(remaining, key=numeric_key, reverse=True)[:3]

    lam1 = sp.simplify(remaining_sorted[0][0])
    lam2 = sp.simplify(remaining_sorted[1][0])
    lam3 = sp.simplify(remaining_sorted[2][0])

    v2 = sp.Matrix(remaining_sorted[0][1])
    v3 = sp.Matrix(remaining_sorted[1][1])
    v4 = sp.Matrix(remaining_sorted[2][1])

    # Final diagonalizability check: eigenvectors must be independent
    P_test = sp.Matrix.hstack(v1, v2, v3, v4)
    if P_test.rank() < 4:
        raise ValueError(
            "Matrix is not diagonalizable (insufficient independent eigenvectors)."
        )

    P = sp.Matrix.hstack(v1, v2, v3, v4)
    D = sp.diag(sp.Integer(1), lam1, lam2, lam3)

    try:
        if P.det() == 0:
            raise ValueError("Eigenvector matrix P is singular; cannot invert.")
        P_inv = sp.simplify(P.inv())
    except Exception:
        # fallback: numeric inversion then nsimplify
        P_inv = sp.simplify(P.evalf().inv())
        P_inv = sp.Matrix([[sp.nsimplify(x) for x in row] for row in P_inv.tolist()])

    # Extract p-values and c-values in the template order
    p_values = [
        sp.simplify(P[0,1]), sp.simplify(P[1,1]), sp.simplify(P[2,1]), sp.simplify(P[3,1]),
        sp.simplify(P[0,2]), sp.simplify(P[1,2]), sp.simplify(P[2,2]), sp.simplify(P[3,2]),
        sp.simplify(P[0,3]), sp.simplify(P[1,3]), sp.simplify(P[2,3]), sp.simplify(P[3,3]),
    ]

    alpha = sp.simplify(P_inv[0,0]); beta = sp.simplify(P_inv[0,1])
    delta = sp.simplify(P_inv[0,2]); gamma = sp.simplify(P_inv[0,3])

    c_values = [
        sp.simplify(P_inv[1,0]), sp.simplify(P_inv[2,0]), sp.simplify(P_inv[3,0]),
        sp.simplify(P_inv[1,1]), sp.simplify(P_inv[2,1]), sp.simplify(P_inv[3,1]),
        sp.simplify(P_inv[1,2]), sp.simplify(P_inv[2,2]), sp.simplify(P_inv[3,2]),
        sp.simplify(P_inv[1,3]), sp.simplify(P_inv[2,3]), sp.simplify(P_inv[3,3]),
    ]

    metadata = {
        'p_values': p_values,
        'c_values': c_values,
        'alpha': alpha,
        'beta': beta,
        'delta': delta,
        'gamma': gamma,
        'lambda_values': (lam1, lam2, lam3),
        'P': P,
        'D': D,
        'P_inv': P_inv
    }

    return P, D, P_inv, metadata


# --- EXPLICIT 4x4 formula (merged) ---
def matrix_power_formula_4x4_explicit(n, meta):
    """
    Build A^n with the explicit template (matching your image/template).
    meta is the dict returned by diagonalize_matrix_4x4.
    """
    # unpack meta
    p_vals = meta['p_values']   # p1..p12 in order: P[0,1],P[1,1],P[2,1],P[3,1], P[0,2],...,P[3,2], P[0,3],...,P[3,3]
    c_vals = meta['c_values']   # c1..c12 in order: P_inv[1,0],P_inv[2,0],P_inv[3,0], P_inv[1,1],...
    alpha = sp.simplify(meta['alpha'])
    beta  = sp.simplify(meta['beta'])
    delta = sp.simplify(meta['delta'])
    gamma = sp.simplify(meta['gamma'])
    lam1, lam2, lam3 = meta['lambda_values']

    # build p-blocks: each block is length-4 vector (rows 0..3)
    p_block1 = [sp.simplify(x) for x in p_vals[0:4]]   # p1..p4  (column 2 of P)
    p_block2 = [sp.simplify(x) for x in p_vals[4:8]]   # p5..p8  (column 3 of P)
    p_block3 = [sp.simplify(x) for x in p_vals[8:12]]  # p9..p12 (column 4 of P)

    # c groups for each output column (each group has 3 elements c_k for lam1,lam2,lam3)
    c_group_col0 = [sp.simplify(x) for x in c_vals[0:3]]   # c1,c2,c3
    c_group_col1 = [sp.simplify(x) for x in c_vals[3:6]]   # c4,c5,c6
    c_group_col2 = [sp.simplify(x) for x in c_vals[6:9]]   # c7,c8,c9
    c_group_col3 = [sp.simplify(x) for x in c_vals[9:12]]  # c10,c11,c12

    # prepare powers
    lam1n = sp.simplify(lam1**n)
    lam2n = sp.simplify(lam2**n)
    lam3n = sp.simplify(lam3**n)

    # build matrix row by row
    rows = []
    for r in range(4):
        p1r = p_block1[r]
        p2r = p_block2[r]
        p3r = p_block3[r]

        # column 0
        col0 = alpha + c_group_col0[0]*p1r*lam1n + c_group_col0[1]*p2r*lam2n + c_group_col0[2]*p3r*lam3n
        # column 1
        col1 = beta  + c_group_col1[0]*p1r*lam1n + c_group_col1[1]*p2r*lam2n + c_group_col1[2]*p3r*lam3n
        # column 2
        col2 = delta + c_group_col2[0]*p1r*lam1n + c_group_col2[1]*p2r*lam2n + c_group_col2[2]*p3r*lam3n
        # column 3
        col3 = gamma + c_group_col3[0]*p1r*lam1n + c_group_col3[1]*p2r*lam2n + c_group_col3[2]*p3r*lam3n

        rows.append([sp.simplify(col0), sp.simplify(col1), sp.simplify(col2), sp.simplify(col3)])

    A_n = sp.Matrix(rows)
    return sp.simplify(A_n)


# --- Keep a simple diagonalization fallback (still useful) ---
def matrix_power_formula_4x4(n, P, D, P_inv):
    Dn = sp.diag(sp.Integer(1), sp.simplify(D[1,1])**n, sp.simplify(D[2,2])**n, sp.simplify(D[3,3])**n)
    A_n = sp.simplify(P * Dn * P_inv)
    return sp.simplify(A_n)


# --- Store values once ---
stored_constants = {
    "c_values": None,
    "p_values": None,
    "lambda_values": None
}

# ------------------ GUI App ------------------
class MatrixApp:
    def __init__(self, root):
        self.current_matrix = None
        self.stationary_dist = None
        self.diag_data = None   # (P, D, P_inv, meta)
        self.matrix_size = None
        self.matrix_signature = None
        self.root = root
        self.root.title("MATRIX CALCULATOR")
        self.root.geometry("950x950")
        self.root.configure(bg=BG_COLOR)

        tk.Label(
            root,
            text="Regular Stochastic Matrix Calculator",
            font=TITLE_FONT,
            bg=BG_COLOR,
            fg=ACCENT_COLOR
        ).pack(pady=5)

        tk.Label(
            root,
            text="Note: Rows must sum to 1 (row-stochastic matrices)",
            font=LABEL_FONT,
            bg=BG_COLOR,
            fg="#555555"
        ).pack(pady=(0,5))

        # ---------- CARD CONTAINER ----------
        card = tk.Frame(
            root,
            bg="white",
            bd=1,
            relief="solid"
        )
        card.pack(padx=30, pady=20)

        self.size_var = tk.IntVar(value=3)

        size_frame = tk.Frame(card, bg="white")
        size_frame.pack(pady=5)

        tk.Label(size_frame, text="Matrix Size:", font=LABEL_FONT, bg="white", fg=TEXT_COLOR).pack(side=tk.LEFT, padx=(6,9))

        for s in [2,3,4]:
            tk.Radiobutton(size_frame,text=f"{s}x{s}",variable=self.size_var,value=s,
                           command=self.build_grid, font=LABEL_FONT, bg="white", fg=TEXT_COLOR, activebackground=BG_COLOR, selectcolor=BG_COLOR).pack(side=tk.LEFT, padx=10)

        self.grid_frame = tk.Frame(card, bg="white")
        self.grid_frame.pack(pady=1)
        self.cells = []
        self.build_grid()

        tk.Label(card, text="Enter n to compute Aⁿ:", font=LABEL_FONT, bg="white", fg=TEXT_COLOR).pack(pady=(10,0))
        self.n_entry = tk.Entry(card, width=6, font=ENTRY_FONT, bg="white",
        fg=TEXT_COLOR, justify="center")
        self.n_entry.insert(0,"1")
        self.n_entry.pack(pady=4, ipady=6)

        btn_frame = tk.Frame(card, bg="white")
        btn_frame.pack(pady=10)

        tk.Button(
            btn_frame,
            text="Compute Fixed Point",
            bg=BTN_COLOR,
            fg="white",
            font=LABEL_FONT,
            command=self.compute_fixed_point
        ).pack(side=tk.LEFT, padx=10)

        tk.Button(
            btn_frame,
            text="Compute Aⁿ",
            bg="#27ae60",
            fg="white",
            font=LABEL_FONT,
            command=self.compute_power
        ).pack(side=tk.LEFT, padx=10)

        # ---- Output frame (keeps layout stable) ----
        output_frame = tk.Frame(root, bg=BG_COLOR)
        output_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        self.output_area = scrolledtext.ScrolledText(
            output_frame,
            font=OUTPUT_FONT,
            width=100,
            height=12,
            wrap=tk.NONE,
            bg="white",
            fg="#222222",
            insertbackground="black",
            padx=10,   # 👈 left & right space
            pady=10
        )

        self.output_area.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Horizontal scrollbar
        x_scroll = tk.Scrollbar(
            output_frame,
            orient=tk.HORIZONTAL,
            command=self.output_area.xview
        )
        x_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        self.output_area.configure(xscrollcommand=x_scroll.set)

    def build_grid(self):
        for widget in self.grid_frame.winfo_children(): widget.destroy()
        self.cells=[]
        size = self.size_var.get()
        for r in range(size):
            row=[]
            for c in range(size):
                e = tk.Entry(
                    self.grid_frame,
                    width=6,
                    justify="center",
                    font=ENTRY_FONT,
                    bg="white",
                    fg=TEXT_COLOR,
                    insertbackground="black"
                )
                e.grid(row=r, column=c, padx=4, pady=4, ipady=6)
                row.append(e)
            self.cells.append(row)

    def read_and_validate_matrix(self):
        size = self.size_var.get()
        A = []

        for r in range(size):
            row = []
            for c in range(size):
                text = self.cells[r][c].get().strip()
                if text == "":
                    raise ValueError(f"Empty entry at a({r+1},{c+1})")
                row.append(Fraction(text))
            A.append(row)

        # Validate stochastic matrix
        validate_stochastic_matrix(A)

        # Detect matrix change
        signature = tuple(tuple(row) for row in A)

        if signature != self.matrix_signature:
            # Matrix changed → reset everything
            self.output_area.delete("1.0", tk.END)
            self.stationary_dist = None
            self.diag_data = None
            self.current_matrix = A
            self.matrix_signature = signature

        return size, A

    def log(self, text):
        self.output_area.insert(tk.END, sympy_to_i(text) + "\n")
        self.output_area.see(tk.END)

    def compute_fixed_point(self):
        try:
            size, A = self.read_and_validate_matrix()

            # If already computed → do nothing
            if self.stationary_dist is not None:
                self.log("• Fixed point already computed for this matrix.\n")
                return

            # Regularity check (optional)
            if not is_regular(A, max_power=50):
                self.log(
                    "⚠ WARNING: Matrix may not be regular.\n"
                    "Convergence to a unique fixed point is not guaranteed."
                )

            self.log("• Original Matrix A:")
            self.log(pretty_matrix(A))

            # Compute stationary distribution
            if size == 2:
                pi = stationary_distribution_formula(A[0][1], A[1][0])
            elif size == 3:
                pi = stationary_distribution_3x3(A)
            else:
                pi = stationary_distribution_4x4(A)

            self.stationary_dist = pi

            pi_str = "   ".join(str(Fraction(p).limit_denominator()) for p in pi)
            self.log(f"\n• Fixed Point t = [ {pi_str} ]\n")

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def compute_power(self):
        try:
            size, A = self.read_and_validate_matrix()

            if self.stationary_dist is None:
                raise ValueError("Compute the fixed point first.")

            n = int(self.n_entry.get())

            if size == 2:
                A_n = matrix_power_formula(A, n)
                self.log(f"\nA^{n} =")
                self.log(pretty_matrix(A_n))
                # Sanity check: row sums
                for i, row in enumerate(A_n):
                    if sum(row) != 1:
                        self.log(f"⚠ WARNING: Row {i+1} of A^{n} does not sum to 1.")

            elif size == 3:
                α, β, δ = [sp.Rational(x) for x in self.stationary_dist]

                a11, a12, _ = A[0]
                a21, a22, _ = A[1]
                a31, a32, _ = A[2]

                b1 = b1_3x3(a11, a12, a21, a22, a31, a32)
                λ1, λ2 = lambdas_3x3(a11, a12, a21, a22, a31, a32, b1)
                p1, p2, p3, p4 = p_values_3x3(a11, a12, a21, a22, a31, a32, b1)
                c1, c2, c3, c4, c5, c6 = c_values_3x3(a11, a12, a21, a22, a31, a32, b1)

                A_n = matrix_power_formula_3x3_explicit(
                    n, α, β, δ, λ1, λ2,
                    p1, p2, p3, p4, c1, c2, c3, c4, c5, c6
                )
                self.log(f"\nA^{n} =")
                self.log(pretty_sympy_matrix(A_n))
                # Sanity check: row sums
                for i in range(3):
                    if sp.simplify(sum(A_n[i, j] for j in range(3)) - 1) != 0:
                        self.log(f"⚠ WARNING: Row {i+1} of A^{n} does not sum to 1.")

            elif size == 4:
                # Ensure fixed point exists
                if self.stationary_dist is None:
                    raise ValueError("Compute the fixed point first.")

                # Diagonalize ONCE per matrix A
                if self.diag_data is None:
                    P, D, P_inv, meta = diagonalize_matrix_4x4(A)
                    self.diag_data = (P, D, P_inv, meta)

                    # --- Verify stationary distribution consistency (same as compute()) ---
                    A_sym = sp.Matrix(A)
                    pi_sym = sp.Matrix([sp.nsimplify(x) for x in self.stationary_dist])

                    residual = sp.simplify(A_sym.T * pi_sym - pi_sym)
                    if residual != sp.zeros(4, 1):
                        raise ValueError("Fixed point verification failed: t A ≠ t.")

                    # ---- PRINT EXACT SAME OUTPUT AS compute() ----
                    self.log("\n• Matrix P (Eigenvectors):")
                    self.log(pretty_sympy_matrix(P))

                    self.log("\n• Diagonal Matrix D (Eigenvalues):")
                    self.log(pretty_sympy_matrix(D))

                    self.log("\n• Matrix P^-1 (Inverse of P):")
                    self.log(pretty_sympy_matrix(P_inv))

                    p_vals = meta['p_values']
                    c_vals = meta['c_values']
                    lam1, lam2, lam3 = meta['lambda_values']

                    self.log("\nValues extracted from P (p1..p12):")
                    self.log(", ".join(f"p{i+1}={sp.simplify(p_vals[i])}" for i in range(12)))

                    self.log("\nValues extracted from P^-1 (c1..c12):")
                    self.log(", ".join(f"c{i+1}={sp.simplify(c_vals[i])}" for i in range(12)))

                    self.log("\nAlpha/Beta/Delta/Gamma:")
                    self.log(
                        f"alpha={meta['alpha']}, beta={meta['beta']}, "
                        f"delta={meta['delta']}, gamma={meta['gamma']}"
                    )

                    self.log("\nEigenvalues:")
                    self.log(f"λ1 = {lam1},  λ2 = {lam2},  λ3 = {lam3}")

                else:
                    # reuse cached diagonalization
                    P, D, P_inv, meta = self.diag_data

                # ---- ALWAYS compute A^n (but do not erase old ones) ----
                A_n = matrix_power_formula_4x4_explicit(n, meta)

                self.log(f"\nA^{n} =")
                self.log(pretty_sympy_matrix(A_n))

                # Sanity check: row sums
                for i in range(4):
                    row_sum = sp.simplify(sum(A_n[i, j] for j in range(4)))
                    if row_sum != 1:
                        self.log(
                            f"⚠ WARNING: Row {i+1} of A^{n} sums to {row_sum}, not 1."
                        )

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def compute(self):
        try:
            self.output_area.delete("1.0",tk.END)
            size = self.size_var.get()
            n = int(self.n_entry.get())
            A = []
            for r in range(size):
                row = []
                for c in range(size):
                    text = self.cells[r][c].get().strip()
                    if text == "":
                        raise ValueError(f"Empty entry at a_({r+1},{c+1})")
                    row.append(Fraction(text))
                A.append(row)
            # ✅ VALIDATION STEP
            validate_stochastic_matrix(A)
            # 2️⃣ Regularity check (OPTIONAL but recommended)
            if not is_regular(A, max_power=50):
                self.log(
                    "⚠ WARNING: Matrix may not be regular.\n"
                    "Convergence to a unique fixed probability vector is not guaranteed."
                )
            # 3️⃣ Safe to continue
            self.log("• Original Matrix A:")
            self.log(pretty_matrix(A))
            # Stationary distribution
            if size==2: pi=stationary_distribution_formula(A[0][1],A[1][0])
            elif size==3: pi=stationary_distribution_3x3(A)
            else: pi=stationary_distribution_4x4(A)
            pi_str="   ".join([str(Fraction(p).limit_denominator()) for p in pi])
            self.log(f"\n• Fixed Point t = [ {pi_str} ]")
            # FLAG
            printed_PD = False
            # A^n
            if size==2:
                A_n=matrix_power_formula(A,n)
                self.log(f"\nA^{n} =")
                self.log(pretty_matrix(A_n))
                # Sanity check: row sums
                for i, row in enumerate(A_n):
                    if sum(row) != 1:
                        self.log(f"⚠ WARNING: Row {i+1} of A^{n} does not sum to 1.")

            elif size == 3:
                α, β, δ = [sp.Rational(x) for x in pi]

                a11, a12, _ = A[0]
                a21, a22, _ = A[1]
                a31, a32, _ = A[2]

                b1 = b1_3x3(a11, a12, a21, a22, a31, a32)
                λ1, λ2 = lambdas_3x3(a11, a12, a21, a22, a31, a32, b1)
                p1, p2, p3, p4 = p_values_3x3(a11, a12, a21, a22, a31, a32, b1)
                c1, c2, c3, c4, c5, c6 = c_values_3x3(a11, a12, a21, a22, a31, a32, b1)

                A_n = matrix_power_formula_3x3_explicit(
                    n, α, β, δ, λ1, λ2,
                    p1, p2, p3, p4, c1, c2, c3, c4, c5, c6
                )

                self.log(f"\nA^{n} =")
                self.log(pretty_sympy_matrix(A_n))
                # Sanity check: row sums
                for i in range(3):
                    if sp.simplify(sum(A_n[i, j] for j in range(3)) - 1) != 0:
                        self.log(f"⚠ WARNING: Row {i+1} of A^{n} does not sum to 1.")

            elif size == 4:
                P, D, P_inv, meta = diagonalize_matrix_4x4(A)

                # --- Verify stationary distribution consistency ---
                A_sym = sp.Matrix(A)

                pi_sym = sp.Matrix([
                        sp.nsimplify(x) for x in stationary_distribution_4x4(A)
                ])

                # Check A^T * pi = pi
                residual = sp.simplify(A_sym.T * pi_sym - pi_sym)

                if residual != sp.zeros(4, 1):
                    raise ValueError(
                        "Fixed point verification failed: t A ≠ t."
                    )

                if not printed_PD:
                    self.log("\n• Matrix P (Eigenvectors):")
                    self.log(pretty_sympy_matrix(P))
                    self.log("\n• Diagonal Matrix D (Eigenvalues):")
                    self.log(pretty_sympy_matrix(D))
                    self.log("\n• Matrix P^-1 (Inverse of P):")
                    self.log(pretty_sympy_matrix(P_inv))

                    p_vals = meta['p_values']
                    c_vals = meta['c_values']
                    lam1, lam2, lam3 = meta['lambda_values']

                    self.log("\nValues extracted from P (p1..p12):")
                    self.log(", ".join(f"p{i+1}={sp.simplify(p_vals[i])}" for i in range(12)))

                    self.log("\nValues extracted from P^-1 (c1..c12):")
                    self.log(", ".join(f"c{i+1}={sp.simplify(c_vals[i])}" for i in range(12)))

                    self.log("\nAlpha/Beta/Delta/Gamma:")
                    self.log(f"alpha={meta['alpha']}, beta={meta['beta']}, delta={meta['delta']}, gamma={meta['gamma']}")

                    self.log("\nEigenvalues:")
                    self.log(f"λ1 = {lam1},  λ2 = {lam2},  λ3 = {lam3}")

                    printed_PD = True

                # convert stationary distribution pi to sympy rationals
                pi_syms = [sp.Rational(str(val)) for val in pi]

                # compute A^n using explicit template based on meta
                A_n_formula = matrix_power_formula_4x4_explicit(n, meta)
                A_n_simplified = sp.simplify(A_n_formula)

                self.log(f"\nA^{n} =")
                self.log(pretty_sympy_matrix(A_n_simplified))
                # Sanity check: row sums
                for i in range(4):
                    row_sum = sp.simplify(sum(A_n_simplified[i, j] for j in range(4)))
                    if row_sum != 1:
                        self.log(
                            f"⚠ WARNING: Row {i+1} of A^{n} sums to {row_sum}, not 1."
                        )

        except Exception as e:
            messagebox.showerror("Error",str(e))

# ------------------ Run App ------------------
root = tk.Tk()

# Improve clarity / scaling
root.tk.call("tk", "scaling", 1.25)

app = MatrixApp(root)
root.mainloop()
