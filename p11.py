import numpy as np
rng = np.random.default_rng(0)

import matplotlib.pyplot as plt


def pca(X):
    mean = X.mean(axis=0)
    X_centered = X - mean
    covariance = X_centered.T @ X_centered / len(X)

    # eigh returns eigenvalues in increasing order; PCA needs decreasing order.
    eigenvalues, components = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    return mean, X_centered, covariance, eigenvalues[order], components[:, order]


def main():

    C = np.array([[3.0, 1.5], [1.5, 1.0]])
    X = rng.multivariate_normal([2, -1], C, size=500)
    mean, X_centered, S, eigenvalues, Q = pca(X)

    # Compute the same principal directions using the SVD of centered data.
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
    V = Vt.T
    agreement = np.abs(np.sum(Q * V, axis=0))

    assert np.allclose(X_centered.mean(axis=0), 0)
    assert np.allclose(Q.T @ Q, np.eye(2))
    assert np.allclose(agreement, 1)
    assert np.allclose(eigenvalues, s ** 2 / len(X))

    # Compare sample directions with the generating covariance C.
    population_values, population_Q = np.linalg.eigh(C)
    order = np.argsort(population_values)[::-1]
    population_values = population_values[order]
    population_Q = population_Q[:, order]
    population_agreement = np.abs(np.sum(Q * population_Q, axis=0))
    explained_ratio = eigenvalues / eigenvalues.sum()

    print("P11. Principal component analysis")
    print("Sample mean:", mean)
    print("Sample covariance:\n", S)
    print("Sample eigenvalues:", eigenvalues)
    print("Principal directions (columns):\n", Q)
    print("Eigenvector/SVD agreement (absolute dot products):", agreement)
    print("s^2 / N:", s ** 2 / len(X))
    print("Population eigenvalues:", population_values)
    print("Sample/population direction agreement:", population_agreement)
    print("First component explained variance:", f"{explained_ratio[0]:.4%}")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(X[:, 0], X[:, 1], s=12, alpha=0.35, label="Data")
    ax.scatter(*mean, color="black", s=35, label="Sample mean")
    for i, color in enumerate(["tab:red", "tab:green"]):
        direction = np.sqrt(eigenvalues[i]) * Q[:, i]
        ax.quiver(*mean, *direction, angles="xy", scale_units="xy", scale=1,
                  color=color, label=f"PC{i + 1}: length sqrt(lambda{i + 1})")
    ax.set(xlabel="x1", ylabel="x2", title="P11: principal directions")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()
    plt.close(fig)

    # Project centered data, then add the mean to restore original coordinates.
    q1 = Q[:, 0]
    scores = X_centered @ q1
    projected_centered = np.outer(scores, q1)
    X_projected = projected_centered + mean
    residuals = X_centered - projected_centered
    error = np.mean(np.sum(residuals ** 2, axis=1))

    assert np.allclose(residuals @ q1, 0)
    assert np.isclose(error, eigenvalues[1])
    print("\nAverage squared reconstruction error:", error)
    print("Discarded eigenvalue lambda2:", eigenvalues[1])

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(X[:, 0], X[:, 1], s=12, alpha=0.25, label="Original")
    ax.scatter(X_projected[:, 0], X_projected[:, 1], s=12,
               color="tab:red", label="Projected onto PC1")
    ax.set(xlabel="x1", ylabel="x2", title="P11: reconstruction using one component")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()
    plt.close(fig)

    # Data close to a two-dimensional subspace of R^10.
    X10 = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
    X10 = X10 + 0.05 * rng.normal(size=(500, 10))
    mean10, centered10, S10, values10, Q10 = pca(X10)
    ratio10 = values10[:2].sum() / values10.sum()
    centered10_rank2 = centered10 @ Q10[:, :2] @ Q10[:, :2].T
    error10 = np.mean(np.sum((centered10 - centered10_rank2) ** 2, axis=1))
    assert np.isclose(error10, values10[2:].sum())

    print("\n10D covariance eigenvalues:", values10)
    print("First two components explained variance:", f"{ratio10:.4%}")
    print("10D average squared reconstruction error:", error10)
    print("Conclusion: the first two eigenvalues dominate; the other eight")
    print("are small and correspond to noise. The data is essentially 2D.")
    print("Sample directions are close to population directions, but finite")
    print("sampling means they need not be exactly equal.")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(np.arange(1, 11), values10, "o-")
    ax.set_xticks(np.arange(1, 11))
    ax.set(xlabel="Principal component", ylabel="Eigenvalue (log scale)",
           title="P11: eigenvalues for data in R^10")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()
    plt.close(fig)
    print("All checks passed.")


if __name__ == "__main__":
    main()
