import numpy as np

def methode_croot(A, b):
    """
    Résout le système linéaire A·x = b en utilisant la méthode CROOT (Cholesky).

    Conditions :
    - A doit être symétrique (A = Aᵀ)
    - A doit être définie positive (tous les pivots > 0)

    Paramètres :
    ------------
    A : liste de listes ou np.ndarray
        Matrice des coefficients (carrée)
    b : liste ou np.ndarray
        Vecteur des constantes

    Retour :
    --------
    x : np.ndarray
        Solution du système
    """

    # --- Étape 1 : Conversion en tableau numpy pour plus de flexibilité ---
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    # Vérifier que la matrice est carrée
    n, m = A.shape
    if n != m:
        raise ValueError("La matrice A doit être carrée pour utiliser la méthode CROOT.")

    # Vérifier que la matrice est symétrique
    if not np.allclose(A, A.T):
        raise ValueError("La matrice A doit être symétrique (A = Aᵀ).")

    # --- Étape 2 : Décomposition de Cholesky ---
    # On cherche L telle que A = L·Lᵀ
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        raise ValueError("La matrice A n'est pas définie positive (impossible de faire la décomposition).")

    # --- Étape 3 : Résolution du système L·y = b (descente avant) ---
    y = np.zeros_like(b, dtype=float)
    for i in range(n):
        somme = np.dot(L[i, :i], y[:i])  # somme des produits précédents
        y[i] = (b[i] - somme) / L[i, i]  # calcul de y_i

    # --- Étape 4 : Résolution du système Lᵀ·x = y (remontée arrière) ---
    x = np.zeros_like(b, dtype=float)
    LT = L.T
    for i in reversed(range(n)):
        somme = np.dot(LT[i, i+1:], x[i+1:])  # somme des produits après le pivot
        x[i] = (y[i] - somme) / LT[i, i]      # calcul de x_i

    return x


# ---------------------------------------------------
# Exemple d’utilisation simple et claire
# ---------------------------------------------------
if __name__ == "__main__":
    print("=== Résolution par la méthode CROOT (Cholesky) ===\n")

    # Exemple : système 3x3 symétrique défini positif
    A = [
        [25, 15, -5],
        [15, 18,  0],
        [-5,  0, 11]
    ]
    b = [350, 400, 200]

    # Appel de la fonction
    solution = methode_croot(A, b)

    # Affichage du résultat
    print("✅ La solution du système est :")
    for i, val in enumerate(solution, start=1):
        print(f"x{i} = {val:.4f}")