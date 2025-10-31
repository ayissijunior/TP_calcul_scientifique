import sympy as sp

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


newton(1,0.25)