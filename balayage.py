import sympy as sp

def balayage(a,b,epsilon):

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
             while ( fonction(x) * fonction( x + epsilon) > 0 ):
                 x += epsilon
             solution =  x + (epsilon)/2
             print('la valeur de la solution est :', solution) 
             return solution  
         else:  
          print("votre fonction n'est pas fonction de la variable que vous avez choisi\n")
          break  

balayage(1,2,0.1)