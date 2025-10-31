import sympy as sp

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

secante(1,2,0.25)
    