import sympy as sp

# ===============================================================================
# implémentation de la méthode de dichothomie
# ===============================================================================

def dichotomie(a,b,epsilon):
    variable = input("entrer le nom de votre variable\n")

    fonction_chaine_caractere = input('entrer une fonction de votre choix\n')

    for i in range(len(fonction_chaine_caractere)):
         if variable == fonction_chaine_caractere[i]:

            #déclarer le nombres de variables dans  la fonction 
            variable= sp.symbols(f'{variable}')
            #transformer la fonction chaine de caractère en fonction python 
            fonction = sp.lambdify(variable,fonction_chaine_caractere)

            x = a
            y = b

            solution = x

            if fonction(y) == 0:
                solution = y
            while (abs(y-x)>= epsilon) and ((fonction(x)*fonction(y)))< 0:
                    solution = (x+y)/2
                    if fonction(x)*fonction(solution) < 0:
                        y = solution
                    else :
                        x = solution
            print('la solution obtenue est :', solution)
            return solution
         else:
              print('le nom de la variable ne correspond pas\n')
              break

# ==========================================================================================
#implémentation de la méthode du balayage
# ==========================================================================================

def balayage(a,b,epsilon):

    variable = input("entrer le nom de votre variable\n")

    fonction_chaine_caractere = input('entrer une fonction de votre choix\n')

    for i in range(len(fonction_chaine_caractere)):
         
         if variable == fonction_chaine_caractere[i]:

             #déclarer le nombres de variables dans  la fonction 
             variable= sp.symbols(f'{variable}')

             #transformer la fonction chaine de caractère en fonction python 
             fonction = sp.lambdify(variable,fonction_chaine_caractere)

             x = a
             y = b
             while ( fonction(x) * fonction( x + epsilon) > 0 ):
                 x += epsilon
             solution =  x + (epsilon)/2
             print('la valeur de la solution est :', solution) 
             return solution  
         else:  
          print('le nom de la variable ne correspond pas \n')
          break  

# ==========================================================================================
#implémentation de la méthode du secante ou de lagrange
# ==========================================================================================

def secante(a,b,epsilon):
    variable = input("Quels est la variable de votre fonction ?\n")

    fonction_chaine = input('entrer votre fonction \n')

    for i in range(len(fonction_chaine)):
        if variable == fonction_chaine[i]:

            variable = sp.symbols(f'{variable}')

            fonction = sp.lambdify(variable,fonction_chaine)

            x0 = a

            x1 = b

            solution = x0

            if fonction(x1) == 0:
                solution = x1
            while ((fonction(x0) * fonction(x1)) < 0) and (abs(x0 - x1) >= epsilon):
                solution = (x0*fonction(x1) - x1*fonction(x0))/(fonction(x1) - fonction(x0))
                if ((fonction(solution) * fonction(x1) ) < 0):
                    x0 =solution
                else:
                    x1 = solution
            print('la solution est :',solution)
            return solution
        else:
         print("votre fonction n'est pas fonction de la variable que vous avez choisi\n")
         break


# ==========================================================================================
#implémentation de la méthode de newton
# ==========================================================================================

def newton(a,epsilon):

    variable = input('Quels est votre variable ?\n')

    fonction_chaine = input('entrer votre fonction \n')
    
    variable = sp.symbols(f'{variable}')

    fonction = sp.sympify(fonction_chaine)

    derive_fonction = sp.diff(fonction,variable)
   

    x0 = a

    solution = x0

    if (derive_fonction.subs(variable,solution) != 0):
        solution = x0 - fonction.subs(variable,x0)/derive_fonction.subs(variable,x0)
    while((derive_fonction.subs(variable,solution)) != 0 and abs(solution - x0) >=epsilon):
        x0 = solution
        solution = x0 - fonction.subs(variable,x0)/derive_fonction.subs(variable,x0)
    print('la solution est :',solution)
    return solution 

#==================================================================================
#resolution d'équation par la méthode du pivot de gauss
#==================================================================================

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

#==================================================================================
#resolution d'équation par la méthode de gauss jordan
#==================================================================================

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

#==================================================================================
#resolution d'équation par la méthode de gauss jordan
#==================================================================================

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
    print("La solution du système est :")
    for i, val in enumerate(solution, start=1):
        print(f"x{i} = {val:.4f}")

