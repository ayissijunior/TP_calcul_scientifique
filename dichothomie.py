import sympy as sp

def dichotomie(a,b,epsilon):
    variable = input("Quels est la variable de votre fonction ?\n")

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
              print("votre fonction n'est pas fonction de la variable que vous avez choisi\n")
              break

dichotomie(1,2,0.1)







