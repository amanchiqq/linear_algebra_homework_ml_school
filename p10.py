import numpy as np
rng = np.random.default_rng(0)

import matplotlib.pyplot as plt


def rank_k_approximation(U, s, Vt, k):
    # Multiplying the columns of U by s avoids building a diagonal matrix.
    return (U[:, :k] * s[:k]) @ Vt[:k, :]


def main():

    # Create the synthetic grayscale image suggested in the exercise.
    m, n = 200, 300
    x = np.linspace(0, 2 * np.pi, n)
    y = np.linspace(0, 2 * np.pi, m)
    xx, yy = np.meshgrid(x, y)
    A = np.sin(xx) * np.cos(yy) + xx / 10
    A = A + 0.1 * rng.normal(size=(m, n))

    # SVD is explicitly allowed in P10.
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    assert np.allclose((U * s) @ Vt, A)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(np.arange(1, len(s) + 1), s, ".-")
    ax.set(xlabel="Index", ylabel="Singular value (log scale)",
           title="P10: singular values")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes = axes.ravel()
    # Use the same intensity limits for all images for a fair comparison.
    vmin, vmax = A.min(), A.max()
    axes[0].imshow(A, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title("Original: 200 x 300")

    print("P10. Image compression with the SVD")
    print("Image shape:", A.shape)
    print("First 10 singular values:", np.round(s[:10], 6))
    print("\n k    Frobenius error    Singular-value tail    Storage ratio")

    for ax, k in zip(axes[1:], [1, 5, 20, 50]):
        A_k = rank_k_approximation(U, s, Vt, k)
        error = np.linalg.norm(A - A_k, ord="fro")
        tail = np.sqrt(np.sum(s[k:] ** 2))
        ratio = k * (m + n + 1) / (m * n)

        assert np.isclose(error, tail)
        print(f"{k:2d}    {error:15.6f}    {tail:19.6f}    {ratio:12.4%}")
        ax.imshow(A_k, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"k={k}, storage={ratio:.2%}")

    axes[-1].set_visible(False)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("P10: best rank-k approximations")
    fig.tight_layout()
    plt.show()
    plt.close(fig)

    # Check the two matrix-norm identities required by the exercise.
    spectral_norm = np.linalg.norm(A, ord=2)
    frobenius_squared = np.linalg.norm(A, ord="fro") ** 2
    assert np.isclose(spectral_norm, s[0])
    assert np.isclose(frobenius_squared, np.sum(s ** 2))

    print("\nSpectral norm:", spectral_norm)
    print("Largest singular value:", s[0])
    print("Squared Frobenius norm:", frobenius_squared)
    print("Sum of squared singular values:", np.sum(s ** 2))
    print("\nConclusion: the first two singular values dominate.")
    print("The noise produces a slower-decaying tail of singular values.")
    print("Larger k reduces the error relative to the noisy input,")
    print("but requires more storage and retains more noise.")
    print("Storage ratios count scalar values, not encoded PNG file sizes.")
    print("All checks passed.")


if __name__ == "__main__":
    main()
