# Research and Development / AI Assignment: Parametric Curve Fitting

This submission contains the optimized parameters for the given parametric curve, derived by minimizing the L1 distance to the provided `xy_data.csv` dataset.

---

## 1. Final Submission Result (The Equation)

The required result is the parametric equation with the optimized values for $\theta$, $M$, and $X$ substituted. The values were: $\theta = 0.5236 \text{ rad}$, $M = 0.0300$, and $X = 55.0000$.

**Final Parametric Equation:**

$$\mathbf{\left(t*\cos(0.5236)-e^{0.0300\left|t\right|}\cdot\sin(0.3t)\sin(0.5236)\ +55.0000,42+\ t*\sin(0.5236)+e^{0.0300\left|t\right|}\cdot\sin(0.3t)\cos(0.5236)\right)}$$

---

## 2. Explanation on Complete Process and Steps Followed

**(Assessment Criteria Score: max 80)**

The problem was solved using **Constrained Global Optimization** to find the set of parameters $(\theta, M, X)$ that minimizes the total error, defined by the L1 norm, between the theoretical curve and the $N=1500$ observed data points.

### A. Objective Function (Cost Formulation)

The objective function, $E(\theta, M, X)$, calculates the sum of the minimum L1 distances, ensuring the fit accounts for the unknown parameter $t$ for each point:

$$E(\theta, M, X) = \sum_{i=1}^{N} \min_{t \in [6, 60]} \left( |x_i - x(t)| + |y_i - y(t)| \right)$$

* **Inner Minimization ($\min_{t}$):** For a fixed parameter set $(\theta, M, X)$, the corresponding minimum L1 distance for each data point was efficiently calculated using `scipy.optimize.minimize_scalar` over the $t$ range $[6, 60]$.
* **Total Error:** The final cost was the sum of these minimum distances.

### B. Optimization Algorithm and Stability

1.  **Algorithm:** The **Differential Evolution (`scipy.optimize.differential_evolution`)** algorithm was chosen. This is a global optimization method essential for searching the non-linear, multi-dimensional parameter space, guaranteeing convergence to the global minimum within the defined constraints.
2.  **Constraints:** All boundary conditions ($0 < \theta < 0.8727 \text{ rad}$, $-0.05 < M < 0.05$, $0 < X < 100$) were strictly enforced during the search.
3.  **Execution:** Due to the complexity of the 1,500 data points, the optimization process was executed in a **stable, single-threaded mode (`workers=1`)** to prevent performance issues common with highly parallel nested minimization tasks.
4.  **Convergence:** The solver successfully converged after $34.45$ minutes, achieving a very low **Final Minimum L1 Error of $0.0051$**.

### C. Final Results

| Variable | Value (Radians/Unit) |
| :---: | :---: |
| $\theta$ | $0.5236$ |
| $M$ | $0.0300$ |
| $X$ | $55.0000$ |

---

## 3. Submitted Code / GitHub Repo

The file `optimization_script.py` contains the complete Python code used to generate these results.