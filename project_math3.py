
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


def is_diagonally_dominant(A):
    A = np.asarray(A, dtype=float)
    diagonal = np.abs(np.diag(A))
    off_diagonal = np.sum(np.abs(A), axis=1) - diagonal
    return diagonal > off_diagonal


def calculate_error(new, old):
    errors = []

    for n, o in zip(new, old):
        if abs(n) > 1e-14:
            error = abs((n - o) / n) * 100
        else:
            error = abs(n - o) * 100

        errors.append(error)

    return np.array(errors)


def calculate_residual(A, b, x):
    return np.linalg.norm(A @ x - b, ord=np.inf)


def jacobi_method(A, b, x0, tolerance, max_iterations):
    n = len(b)
    x = np.array(x0, dtype=float)
    history = []
    converged = False

    for iteration in range(1, max_iterations + 1):
        old_x = x.copy()
        new_x = np.zeros(n)

        for i in range(n):
            summation = 0

            for j in range(n):
                if i != j:
                    summation += A[i][j] * old_x[j]

            new_x[i] = (b[i] - summation) / A[i][i]

        errors = calculate_error(new_x, old_x)
        max_error = np.max(errors)
        x = new_x.copy()

        history.append({
            "Iteration": iteration,
            **{f"x{i+1}": x[i] for i in range(n)},
            "Maximum Error (%)": max_error,
            "Residual": calculate_residual(A, b, x)
        })

        if max_error < tolerance:
            converged = True
            break

    return {
        "solution": x,
        "history": pd.DataFrame(history),
        "iterations": len(history),
        "converged": converged
    }


def gauss_seidel_method(A, b, x0, tolerance, max_iterations):
    n = len(b)
    x = np.array(x0, dtype=float)
    history = []
    converged = False

    for iteration in range(1, max_iterations + 1):
        old_x = x.copy()

        for i in range(n):
            summation = 0

            for j in range(n):
                if i != j:
                    summation += A[i][j] * x[j]

            x[i] = (b[i] - summation) / A[i][i]

        errors = calculate_error(x, old_x)
        max_error = np.max(errors)

        history.append({
            "Iteration": iteration,
            **{f"x{i+1}": x[i] for i in range(n)},
            "Maximum Error (%)": max_error,
            "Residual": calculate_residual(A, b, x)
        })

        if max_error < tolerance:
            converged = True
            break

    return {
        "solution": x.copy(),
        "history": pd.DataFrame(history),
        "iterations": len(history),
        "converged": converged
    }


st.set_page_config(
    page_title="Math 3 Numerical Analysis Project",
    page_icon="📐",
    layout="wide"
)

st.title("Math 3 - Numerical Analysis Project")
st.header("Solving Systems of Linear Equations")
st.subheader("Gauss-Jacobi Method vs Gauss-Seidel Method")

st.write(
    "This application solves systems of linear equations "
    "using two iterative numerical methods and compares "
    "their convergence performance."
)

st.sidebar.header("Problem Settings")

n = st.sidebar.number_input(
    "Number of Unknowns",
    min_value=2,
    max_value=10,
    value=3
)

tolerance = st.sidebar.number_input(
    "Error Tolerance (%)",
    min_value=0.000001,
    value=1.0
)

max_iterations = st.sidebar.number_input(
    "Maximum Iterations",
    min_value=1,
    value=500
)

st.header("Enter Your Linear System")

default_A = """8 1 1
2 4 1
1 3 5"""

A_text = st.text_area(
    "Enter matrix A (one row per line)",
    value=default_A if n == 3 else "",
    height=150
)

col1, col2 = st.columns(2)

with col1:
    b_text = st.text_input(
        "Right-Hand Side Vector b",
        value="8 4 5" if n == 3 else ""
    )

with col2:
    x0_text = st.text_input(
        "Initial Guess x0",
        value="0 0 0" if n == 3 else ""
    )

if st.button("Run Both Methods", type="primary"):

    try:
        A = np.array([
            [float(value) for value in line.replace(",", " ").split()]
            for line in A_text.strip().splitlines()
            if line.strip()
        ])

        b = np.array([
            float(value)
            for value in b_text.replace(",", " ").split()
        ])

        x0 = np.array([
            float(value)
            for value in x0_text.replace(",", " ").split()
        ])

        if A.shape != (n, n):
            raise ValueError(
                "Matrix A must be square and match the number of unknowns."
            )

        if len(b) != n or len(x0) != n:
            raise ValueError(
                "Vectors b and x0 must contain exactly n values."
            )

        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)) or not np.all(np.isfinite(x0)):
            raise ValueError("All inputs must be finite numbers.")

        if np.any(np.abs(np.diag(A)) < 1e-14):
            raise ValueError("Diagonal elements must not be zero.")

        dominance = is_diagonally_dominant(A)

        st.header("1. Diagonal Dominance Check")

        if np.all(dominance):
            st.success("The matrix is strictly diagonally dominant.")
        else:
            st.warning(
                "The matrix is not strictly diagonally dominant. "
                "Convergence is not guaranteed."
            )

        jacobi = jacobi_method(
            A, b, x0, tolerance, max_iterations
        )

        gauss_seidel = gauss_seidel_method(
            A, b, x0, tolerance, max_iterations
        )

        try:
            exact_solution = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            exact_solution = None

        st.header("2. Methods Comparison")

        comparison = pd.DataFrame({
            "Method": [
                "Gauss-Jacobi",
                "Gauss-Seidel"
            ],
            "Iterations": [
                jacobi["iterations"],
                gauss_seidel["iterations"]
            ],
            "Convergence": [
                "Yes" if jacobi["converged"] else "No",
                "Yes" if gauss_seidel["converged"] else "No"
            ],
            "Final Error (%)": [
                jacobi["history"]["Maximum Error (%)"].iloc[-1],
                gauss_seidel["history"]["Maximum Error (%)"].iloc[-1]
            ],
            "Residual": [
                jacobi["history"]["Residual"].iloc[-1],
                gauss_seidel["history"]["Residual"].iloc[-1]
            ]
        })

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.header("3. Final Solutions")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Gauss-Jacobi")

            for i, value in enumerate(jacobi["solution"]):
                st.write(f"x{i+1} = {value:.8f}")

            st.write(f"Iterations: {jacobi['iterations']}")

        with col2:
            st.subheader("Gauss-Seidel")

            for i, value in enumerate(gauss_seidel["solution"]):
                st.write(f"x{i+1} = {value:.8f}")

            st.write(f"Iterations: {gauss_seidel['iterations']}")

        if exact_solution is not None:
            st.subheader("Direct Solution Reference")

            for i, value in enumerate(exact_solution):
                st.write(f"x{i+1} = {value:.8f}")

        st.header("4. Convergence Graph")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(
            jacobi["history"]["Iteration"],
            jacobi["history"]["Maximum Error (%)"],
            marker="o",
            label="Gauss-Jacobi"
        )

        ax.plot(
            gauss_seidel["history"]["Iteration"],
            gauss_seidel["history"]["Maximum Error (%)"],
            marker="s",
            label="Gauss-Seidel"
        )

        ax.axhline(
            y=tolerance,
            linestyle="--",
            label="Error Tolerance"
        )

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Maximum Error (%)")
        ax.set_title("Convergence Comparison")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

        st.header("5. Iteration History")

        tab1, tab2 = st.tabs([
            "Gauss-Jacobi",
            "Gauss-Seidel"
        ])

        with tab1:
            st.dataframe(
                jacobi["history"],
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Jacobi Results",
                jacobi["history"].to_csv(index=False),
                "jacobi_results.csv",
                "text/csv"
            )

        with tab2:
            st.dataframe(
                gauss_seidel["history"],
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Gauss-Seidel Results",
                gauss_seidel["history"].to_csv(index=False),
                "gauss_seidel_results.csv",
                "text/csv"
            )

        st.header("6. Conclusion")

        if jacobi["converged"] and gauss_seidel["converged"]:

            if jacobi["iterations"] > gauss_seidel["iterations"]:
                st.success(
                    "Gauss-Seidel converged faster than Gauss-Jacobi."
                )

            elif jacobi["iterations"] < gauss_seidel["iterations"]:
                st.success(
                    "Gauss-Jacobi converged faster than Gauss-Seidel."
                )

            else:
                st.info(
                    "Both methods required the same number of iterations."
                )

        else:
            st.warning(
                "At least one method did not reach the required tolerance."
            )

    except Exception as error:
        st.error(f"Error: {error}")

st.divider()

st.markdown(
    """
    **Course:** Math 3 - Numerical Analysis

    **Project Topic:** Solving Systems of Linear Equations

    **Methods:** Gauss-Jacobi and Gauss-Seidel
py -m streamlit run project_math3.py
    **Programming Language:** Python

    **GUI Framework:** Streamlit

    **Team Members:** 3
    """
)
