# Numerical Analysis Project — Math 3

An interactive desktop application developed for **Numerical Analysis (Math 3)** at **Monufia National University**.

- Solves user-defined mathematical functions through an interactive **GUI**.
- Implements core **Numerical Integration** and **Open Root-Finding** methods.
- Compares accuracy, iterations, and convergence using **tables and plots**.

---

## Project Scope & Implemented Topics

### 1. Numerical Integration
Approximates definite integrals $\int_{a}^{b} f(x)\,dx$ for user-defined functions over custom intervals $[a, b]$:
- **Trapezoidal Rule:** Approximates the area under the curve using linear segments across $n$ subintervals.
- **Simpson's Rule:** Uses parabolic arcs for higher-order polynomial accuracy across even subintervals.

### 2. Open Methods (Root Finding)
Finds real roots of nonlinear equations $f(x) = 0$ starting from initial guesses without requiring a closed bracketing interval:
- **Newton-Raphson Method:** Iterative tangent-line approximation utilizing $f(x)$ and its derivative $f'(x)$ for quadratic convergence.
- **Secant Method:** Derivative-free finite-difference approximation using two initial points $(x_0, x_1)$.

---

## Key Features

- **Interactive Graphical User Interface (GUI):**
  - Accepts arbitrary user-defined mathematical functions $f(x)$ (not restricted to predefined examples).
  - Supports full customization of problem parameters, including integration bounds $[a, b]$, subintervals $n$, initial guesses, stopping error tolerance ($\varepsilon$), and maximum iterations.
  - Displays step-by-step numerical outputs, final approximations, and visual plots in real time.
- **Comprehensive Method Comparison:**
  - Compares **Trapezoidal vs. Simpson's Rule** and **Open Methods** across key performance metrics:
    - **Accuracy & Error Analysis** (approximate and relative error)
    - **Number of Iterations / Subintervals**
    - **Convergence Behavior**
    - **Computational Efficiency**
  - Presents comparative results clearly through structured **iteration/comparison tables** and **graphical visualizations**.

---

## Tech Stack

- **Language:** Python
- **Numerical & Symbolic Computation:** NumPy, SymPy
- **Data Visualization:** Matplotlib
- **Graphical User Interface:** Tkinter

---

## Getting Started

### Prerequisites
- Python 3.10+
- Required packages:
  ```bash
  pip install numpy sympy matplotlib
  ```

### Running the Application
1. Open a terminal inside the project directory (`Math 3`).
2. Run the main application script:
   ```bash
   python main.py
   ```
3. Select the desired category (**Numerical Integration** or **Open Methods**), enter your mathematical function $f(x)$ and parameters, and click **Calculate / Compare** to view the tables and graphs.

---

## Author

- **Mostafa Embaby** — Computer Science (Machine Learning), Monufia National University  
  Email: `fawzymostafa646@gmail.com`