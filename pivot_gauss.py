import numpy as np

def pivot_de_gauss(A, b, eps=1e-12):
    """
    Résout un système linéaire A·x = b avec la méthode du pivot de Gauss.
    (Utilise la bibliothèque NumPy pour simplifier les calculs.)
    
    Paramètres :
    ------------
    A : liste de listes ou np.ndarray
        Matrice des coefficients (m équations, n inconnues)
    b : liste ou np.ndarray
        Vecteur des constantes (taille m)
    eps : float
        Tolérance pour considérer un nombre comme nul (par défaut 1e-12)
    
    Retour :
    --------
    Un dictionnaire contenant :
        - 'type' : 'unique', 'infinies' ou 'incompatible'
        - 'solution' : tableau numpy (si solution unique)
        - 'message' : explication du résultat
    """

    # Convertir les entrées en tableaux numpy pour faciliter les opérations
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    # Récupérer les dimensions de la matrice A
    m, n = A.shape

    # Créer la matrice augmentée [A | b]
    M = np.hstack((A, b.reshape(-1, 1)))

    # Boucle sur chaque colonne (chaque variable)
    for i in range(min(m, n)):
        # Étape 1 : Recherche du pivot (le plus grand élément absolu en dessous de la ligne i)
        pivot = np.argmax(abs(M[i:, i])) + i

        # Si le pivot est trop petit (≈ 0), passer à la colonne suivante
        if abs(M[pivot, i]) < eps:
            continue

        # Étape 2 : Échanger la ligne pivot avec la ligne courante (i)
        if pivot != i:
            M[[i, pivot]] = M[[pivot, i]]

        # Étape 3 : Normaliser la ligne pivot (le pivot devient 1)
        M[i] = M[i] / M[i, i]

        # Étape 4 : Éliminer les autres lignes
        for j in range(m):
            if j != i:
                M[j] = M[j] - M[j, i] * M[i]

    # Après élimination : M = [A' | b']

    # Séparer la nouvelle matrice A' et le vecteur b'
    A_red = M[:, :-1]
    b_red = M[:, -1]

    # Calculer le rang de A et le rang de la matrice augmentée
    rang_A = np.sum(np.any(abs(A_red) > eps, axis=1))
    rang_Ab = np.sum(np.any(abs(M) > eps, axis=1))

    # Cas 1 : système incompatible
    if rang_A < rang_Ab:
        return {
            'type': 'incompatible',
            'message': "Le système n'a aucune solution (incompatible)."
        }

    # Cas 2 : solutions infinies (rang < nombre d'inconnues)
    if rang_A < n:
        return {
            'type': 'infinies',
            'message': "Le système admet une infinité de solutions (sous-déterminé)."
        }

    # Cas 3 : solution unique (rang = n)
    # Les valeurs de la dernière colonne correspondent à la solution
    solution = b_red


    return {
        'type': 'unique',
        'solution': solution,
        'message': "Le système admet une solution unique."
    }

# --------------------------------------------------------
#  Exemple d'utilisation très simple pour n'importe qui
# --------------------------------------------------------
if __name__ == "__main__":

    # L'utilisateur entre la taille du système
    n = int(input("Entrez le nombre d'inconnues  : "))

    # Saisie de la matrice A
    print("\nEntrez les coefficients de la matrice A (ligne par ligne) :")
    A = []
    for i in range(n):
        ligne = input(f"  Ligne {i+1} : ").split()
        A.append([float(x) for x in ligne])

    # Saisie du vecteur b
    print("\nEntrez les valeurs du vecteur b :")
    b = [float(x) for x in input("  → ").split()]

    # Appel de la fonction
    resultat = pivot_de_gauss(A, b)

    # Affichage des résultats
    print("\n--- Résultat ---")
    print(resultat['message'])

    if resultat['type'] == 'unique':
        print("Solution unique :")
        for i, val in enumerate(resultat['solution'], start=1):
            print(f"  x{i} = {val:.4f}")
    elif resultat['type'] == 'infinies':
        print(" Il existe une infinité de solutions.")
    elif resultat['type'] == 'incompatible':
        print(" Aucune solution n'existe.")
