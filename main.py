#!/usr/bin/python3

import csv
import asyncio
import numpy as np
import time

from rich.console import Console
from rich.live import Live
from rich.spinner import Spinner

from random import randint

def hypothesis(lx, theta, h_theta, m, postTraining=False, ly=None, tpl=None):
    try:
        if postTraining and ly is not None and tpl is not None:
            mY, etY = tpl
            for r in range(m):
                h_theta[r] = etY * np.sum(theta * lx[r]) + mY # prédiction et dénormalisation
                ly[r] = etY*ly[r]+mY
                console.print(f"Prédiction {r+1} : h(x^{r})={h_theta[r]}{f", valeur réelle y[{r}]={ly[r]}"}")
        else:
            for r in range(m):
                h_theta[r] = np.sum(theta * lx[r])
    except Exception as e:
        print(e)

def cost(theta, h_theta, y, n, m):
    # fonction de cout pour l'hypothese produite dans le modele de regression linéaire
    assert np.size(h_theta) == np.size(y), "Erreur: le nombre de prédictions est différent du nombre de valeurs réelles"
    predictionError = 0
    ecartMoyen = 0
    for i in range(m):
        # print(f"Etape {i}: h_theta-y = {h_theta[i]-y[i]}")
        ecartMoyen += abs(h_theta[i]-y[i])
        predictionError += (h_theta[i]-y[i])**2 # erreur au carré de la i-ème ligne
    predictionError *= 1/(2*m)
    ecartMoyen /= m
    return predictionError, ecartMoyen

def gradient(x, h_theta, y, i, j):
    # retourne le gradient par rapport à theta_j de la fonction coût en prenant uniquement le ième échantillon 
    return x[j]*(h_theta[i] - y[i])

def batch_gradient_descent(x, theta, h_theta, y, n, m, alpha):
    # met à jour les paramètres theta en calculant le gradient de la fonction de cout
    erreur = cost(theta, h_theta, y, n, m)
    gradientJTheta_j = 0
    
    for j in range(0,n+1):
        # j est l'indice du paramètre theta
        for i in range(m):
            # i est l'indice de la ligne
            gradientJTheta_j += x[i][j] * ( h_theta[i] - y[i] )
        gradientJTheta_j /= m
        theta[j] = theta[j] - alpha * gradientJTheta_j
        gradientJTheta_j = 0
    return theta

def normalisation(l:list, moy, etype):
    if etype != 0:
        l[:] = (l-moy)/etype
    else:
        l[:] = (l-moy)/2
    return l

def ecart_type(l:list, n:int, moy:float):
    etype=0
    for i in range(n):
        etype += (l[i]-moy)**2
    etype = ((1/n)*etype)**(1/2)
    return etype


def entrainement(n:int, m:int, trainingset, steps, alpha, theta=None):
    # assert len(trainingset) == m, f'Error, size(trainingset)={len(trainingset)} != {m}'

    lx = np.hstack([np.ones((m, 1)), trainingset[:, 1:]]) # la première colonne x0 sert juste d'identité quand on la multiplie à theta[0]
    if theta is None: 
        theta = np.ones(n+1)
    ly = np.array(trainingset[:, 0]) # real data prices

    B = lx[:, 1]
    moyenneX1 = np.sum(B)/m
    etypeX1 = ecart_type(B, m, moyenneX1)

    B = normalisation(B, moyenneX1, etypeX1)
    lx[:, 1] = B # remplace pour chaque ligne, la 1ère colonne par sa valeur normalisée
    
    moyenneY = np.sum(ly)/m
    etypeY = ecart_type(ly, m, moyenneY)
    ly = normalisation(ly, moyenneY, etypeY)

    predictions = np.zeros(m, dtype=float)
    '''Calcul de la première hypothèse'''
    hypothesis(lx, theta, predictions, m)

    #console.print(f"Erreur étape 0 = {cost(theta, predictions, ly, n, m)}")

    nbStepsMax = steps
    alpha = alpha
    t:int = 1
    erreur_t1 = cost(theta, predictions, ly, n, m)[0]
    erreur_t2 = 0
    ecart = abs(erreur_t2-erreur_t1)
    while ecart > 0.000001 and t < nbStepsMax:
        theta = batch_gradient_descent(x=lx, theta=theta, h_theta=predictions, y=ly, n=n, m=m, alpha=alpha)
        #console.print(f"Theta {t}-ème itération = {theta}")
        '''Calcul de la nouvelle hypothèse avec theta actualisé'''
        hypothesis(lx, theta, predictions, m)
        erreur_t2 = cost(theta, predictions, ly, n, m)[0]
        ecart = abs(erreur_t2-erreur_t1)
        erreur_t1 = erreur_t2
        #console.print(f"t = {t}   J = {erreur_t2:.4e}   |dJ| = {ecart:.1e}")
        time.sleep(0.001)
        t += 1
    
    console.print(f"\n\n\n\nParamètres finaux: {theta}")
    return theta


def validation(n:int, m:int, validation_set, steps, theta, alpha, profondeur):
    assert isinstance(profondeur,int) and profondeur > 0, 'La profondeur est un entier positif'
    lx = np.hstack([np.ones((m, 1)), validation_set[:, 1:]]) 
    ly = np.array(validation_set[:, 0]) 

    B = lx[:, 1]
    moyenneX1 = np.sum(B)/m
    etypeX1 = ecart_type(B, m, moyenneX1)

    B = normalisation(B, moyenneX1, etypeX1)
    lx[:, 1] = B 

    moyenneY = np.sum(ly)/m
    etypeY = ecart_type(ly, m, moyenneY)
    ly = normalisation(ly, moyenneY, etypeY)

    predictions = np.zeros(m, dtype=float)

    hypothesis(lx, theta, predictions, m)

    alpha_min = alpha*3**(-profondeur) # alpha qui minimise le cout final
    erreur_min = 1e+20 # arbitrairement assez grand pour être > aux erreurs calculées
    best_theta = theta
    theta_init = theta
    nbStepsMax = steps
    bests = []
    for beta in [alpha*3**i for i in range(-profondeur, profondeur+1)]:
        print(f"\n{'-'*30} ALPHA = {beta:.4f} {'-'*30}\n\n")
        t:int = 1
        theta = theta_init
        erreur_t1 = cost(theta, predictions, ly, n, m)[0]
        erreur_t2 = 0
        ecart = abs(erreur_t2-erreur_t1)
        
        if beta == alpha*3**(-profondeur): #initialisation de l'erreur minimale avec la première erreur pour comparer aux futures
            erreur_min = erreur_t1
        
        while ecart > 0.000001 and t < nbStepsMax:
            theta = batch_gradient_descent(lx, theta, predictions, ly, n, m, beta)
            #console.print(f"Theta {t}-ème itération = {theta}")
    
            hypothesis(lx, theta, predictions, m)
            erreur_t2 = cost(theta, predictions, ly, n, m)[0]
            if erreur_t2 > 1e+100:
                # arrete le processus d'amélioration du theta pour alpha=beta si les couts divergent
                break
            ecart = abs(erreur_t2-erreur_t1)
            #console.print(f"t = {t}   J = {erreur_t2:.4e}   |dJ| = {ecart:.1e}")
            erreur_t1 = erreur_t2
            time.sleep(0.001)
            t += 1

        if erreur_t2 > 1e+100 : 
            console.print("\tDivergence")
            continue

        if erreur_t2 < erreur_min:
            erreur_min = erreur_t2
            alpha_min = beta
            best_theta = theta.copy() 
        console.print(f"theta = {theta}")

    theta = best_theta.copy()
    console.print(f"\n\n\n\nParamètres finaux post validation: {theta}\nErreur = {erreur_min}\tAlpha = {alpha_min}")
    return theta




def test(n:int, m:int, test_set, theta):

    lx = np.hstack([np.ones((m, 1)), test_set[:, 1:]])
    ly = np.array(test_set[:, 0])
    
    B = lx[:, 1]
    moyenneX1 = np.sum(B)/m
    etypeX1 = ecart_type(B, m, moyenneX1)
    B = normalisation(B, moyenneX1, etypeX1)
    lx[:, 1] = B

    moyenneY = np.sum(ly)/m
    etypeY = ecart_type(ly, m, moyenneY)
    ly = normalisation(ly, moyenneY, etypeY)

    predictions = np.zeros(m, dtype=float)
    
    console.print("\nCalcul des hypothèses sur le reste des données avec la valeur de theta calculée dans la phase d'entrainement\n")
    tpl = (moyenneY, etypeY)
    hypothesis(lx, theta, predictions, m, True, ly, tpl)

    erreur, ecartMoyen = cost(theta, predictions, ly, n, m)
    console.print(f"\nErreur produite par la prédiction post-entrainement: J={erreur}.\nEcart moyen entre les valeurs calculées et la valeur réelle associée: D={ecartMoyen}.")

async def validation_async(n:int, m:int, validation_set, steps, theta, alpha, profondeur):
    spinner = Spinner("boxBounce2", text="Validation (phase 2)...")

    with Live(spinner,console=console,refresh_per_second=10,transient=True,):
        return await asyncio.to_thread(validation, n, m, validation_set, steps, theta, alpha, profondeur)

async def entrainement_async(n:int, m:int, trainingset, steps, alpha):
    spinner = Spinner("dots", text="Training (phase 1)...")

    with Live(spinner,console=console,refresh_per_second=10,transient=True,):
        return await asyncio.to_thread(entrainement,n, m, trainingset, steps, alpha)

console = Console()

async def programme(params = (0.7, 10000, 12, 0.1, 3)):
    try:
        ratio, steps, nbFeatures, alpha, profondeur = params
        path = f"Housing_shuffle{randint(1,10)}.csv"
        console.print(f"Choix du data set {path}")
        #path = "Housing_shuffle7.csv"
        with open(path, 'r', newline="") as f:
            reader = csv.reader(f, delimiter=',', quotechar='|')
            
            dataset = np.array( list(reader) )
            
            p = ratio # ratio de données pour l'entrainement
            n = nbFeatures # nombre de features
            dataset_size = len(dataset)
            m1 = int(dataset_size * p) # nombre d'échantillons pour l'entrainement
            m2 = (dataset_size - m1) // 2 #nbr d'échantillons de validation
            m3 = dataset_size - m1 - m2 #taille de l'ensemble de test
            m = m1 + m2 + m3
            
            # phase d'entrainement
            print(f"\n{'-'*40} Phase Entrainement {'-'*40}\n")
            nbStepsMax = steps
            alpha = alpha
            
            training_set = dataset[:m1, ::]
            training_set = training_set.astype('float')
            # début de l'entrainement
            theta = await entrainement_async(n, m1, training_set, nbStepsMax, alpha)
            print(f"\n{'-'*40} Fin Entrainement {'-'*40}\n")

            #phase de validation (ajustement du taux d'apprentissage)
            print(f"\n{'-'*40} Phase Validation {'-'*40}\n")
            profondeur = profondeur

            validation_set = dataset[m1:m1+m2, ::]
            validation_set = validation_set.astype('float')
            # début de validation
            theta = await validation_async(n, m2, validation_set, nbStepsMax, theta, alpha, profondeur)
            print(f"\n{'-'*40} Fin Validation {'-'*40}\n")

            # phase de test
            print(f"\n{'-'*40} Phase Test {'-'*40}\n")

            test_set = dataset[m1+m2:m:, ::]
            test_set = test_set.astype('float')
            #début du test
            test(n, m3, test_set, theta)
            print(f"\n{'-'*40} Fin Test {'-'*40}\n")
            
            console.print(f"Choix du data set {path}")
    except TypeError:
        console.print_exception()
    except ValueError:
        console.print_exception()
    except FileNotFoundError:
        print(f"Le fichier '{path}' n'existe pas ou est situé ailleurs.")
    

def call(p) :
    params = []
    for elt in p.values() : params.append(elt) 
    asyncio.run(programme(params))

def main():
    asyncio.run(programme())

if __name__ == "__main__":
    main()
