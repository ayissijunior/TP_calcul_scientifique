import numpy as np

def gauss_jordan(A, b, eps=1e-12):
    """
    Résout un système linéaire A·x = b par la méthode de Gauss–Jordan.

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
        - 'message' : texte explicatif
    """

    # Convertir les entrées en tableaux numpy pour faciliter les calculs
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    # Récupérer les dimensions de la matrice
    m, n = A.shape

    # Créer la matrice augmentée [A | b]
    M = np.hstack((A, b.reshape(-1, 1)))

    # Appliquer l’élimination de Gauss–Jordan
    for i in range(min(m, n)):
        # Étape 1 : Recherche du pivot maximum en valeur absolue
        pivot = np.argmax(abs(M[i:, i])) + i

        # Si le pivot est trop petit, on passe à la colonne suivante
        if abs(M[pivot, i]) < eps:
            continue

        # Étape 2 : Échanger la ligne pivot avec la ligne courante (pour avoir le meilleur pivot en haut)
        if pivot != i:
            M[[i, pivot]] = M[[pivot, i]]

        # Étape 3 : Normaliser la ligne pivot (le pivot devient 1)
        M[i] = M[i] / M[i, i]

        # Étape 4 : Éliminer toutes les autres lignes (au-dessus et au-dessous)
        for j in range(m):
            if j != i:
                M[j] = M[j] - M[j, i] * M[i]

    # Après cette boucle, la matrice A est réduite à une forme échelonnée réduite (identité si solution unique)

    # Séparer la partie A' et le vecteur b' de la matrice augmentée
    A_red = M[:, :-1]
    b_red = M[:, -1]

    # Calculer les rangs pour savoir quel type de solution existe
    rang_A = np.sum(np.any(abs(A_red) > eps, axis=1))
    rang_Ab = np.sum(np.any(abs(M) > eps, axis=1))

    # Cas 1 : système incompatible
    if rang_A < rang_Ab:
        return {
            'type': 'incompatible',
            'message': " Le système n'a aucune solution (incompatible)."
        }

    # Cas 2 : solutions infinies (rang < nombre d'inconnues)
    if rang_A < n:
        return {
            'type': 'infinies',
            'message': " Le système admet une infinité de solutions (sous-déterminé)."
        }

    # Cas 3 : solution unique
    solution = b_red
    return {
        'type': 'unique',
        'solution': solution,
        'message': " Le système admet une solution unique."
    }


# ---------------------------------------------------
#  Exemple d’utilisation simple et claire
# ---------------------------------------------------
if __name__ == "__main__":
    print("=== Résolution par la méthode de Gauss–Jordan ===\n")

    # Exemple : système à 3 équations et 3 inconnues
    A = [
        [2, 1, -1],
        [-3, -1, 2],
        [-2, 1, 2]
    ]
    b = [8, -11, -3]

    # Appel de la fonction
    resultat = gauss_jordan(A, b)

    # Affichage des résultats
    print(resultat['message'])
    if resultat['type'] == 'unique':
        for i, val in enumerate(resultat['solution'], start=1):
            print(f"x{i} = {val:.4f}")