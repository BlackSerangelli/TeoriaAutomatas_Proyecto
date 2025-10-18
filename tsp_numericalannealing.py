"""
Problema del Viajero (Travelling Salesman Problem)
Solución usando Numerical Annealing (Recocido Simulado)
Autor: Jorge Serangelli, Luz Colunga
"""

import math
import random

# ---------------- FUNCIONES DE UTILIDAD ---------------- #

def leer_puntos(nombre_archivo):
    #Lee un archivo .txt con formato: id x y
    puntos = {}
    with open(nombre_archivo, "r") as archivo:
        for linea in archivo:
            partes = linea.split()
            if len(partes) >= 3:
                indice = int(partes[0])
                x, y = float(partes[1]), float(partes[2])
                puntos[indice] = (x, y)
    return puntos

    
def distancia_euclidea(a, b):
    #Calcula la distancia euclídea entre dos puntos (x1, y1) y (x2, y2).
    return math.hypot(a[0] - b[0], a[1] - b[1])


def matriz_distancias(puntos):
    #Crea una matriz de distancias entre todos los puntos.
    n = len(puntos)
    D = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            D[i][j] = distancia_euclidea(puntos[i], puntos[j])
    return D


def longitud_ruta(ruta, D):
    #Devuelve la longitud total de una ruta según la matriz de distancias.
    return sum(D[ruta[i]][ruta[i + 1]] for i in range(len(ruta) - 1))


def ruta_vecino_mas_cercano(puntos, D, inicio=1, fin=None):
    #Heurística inicial del vecino más cercano, fijando inicio y fin.
    n = len(puntos)
    if fin is None:
        fin = n
    no_visitados = set(range(1, n + 1))
    no_visitados.discard(inicio)
    no_visitados.discard(fin)
    ruta = [inicio]
    actual = inicio

    while no_visitados:
        # penaliza levemente la distancia al final para guiar la ruta
        siguiente = min(no_visitados, key=lambda k: D[actual][k] + 0.1 * D[k][fin])
        ruta.append(siguiente)
        no_visitados.remove(siguiente)
        actual = siguiente

    ruta.append(fin)
    return ruta


def dos_opt_fijo(ruta, D):
    #Mejora local usando 2-opt (con extremos fijos).
    mejor = ruta[:]
    mejorado = True
    while mejorado:
        mejorado = False
        for i in range(1, len(mejor) - 2):
            for j in range(i + 1, len(mejor) - 1):
                a, b = mejor[i - 1], mejor[i]
                c, d = mejor[j], mejor[j + 1]
                delta = D[a][c] + D[b][d] - D[a][b] - D[c][d]
                if delta < -1e-9:
                    mejor[i:j + 1] = reversed(mejor[i:j + 1])
                    mejorado = True
    return mejor


def numerical_annealing(ruta_inicial, D, T0=200.0, Tf=1e-4, alfa=0.9995, iteraciones=300_000):
    #Aplica el algoritmo de Numerical Annealing sobre una ruta inicial.
    actual = ruta_inicial[:]
    mejor = ruta_inicial[:]
    costo_actual = longitud_ruta(actual, D)
    mejor_costo = costo_actual
    T = T0
    n = len(actual)

    for _ in range(iteraciones):
        if T < Tf:
            break
        # se eligen dos índices aleatorios para intercambiar segmento
        i = random.randint(1, n - 3)
        j = random.randint(i + 1, n - 2)
        a, b = actual[i - 1], actual[i]
        c, d = actual[j], actual[j + 1]
        delta = D[a][c] + D[b][d] - D[a][b] - D[c][d]

        # acepta el cambio si mejora o con cierta probabilidad
        if delta < 0 or math.exp(-delta / T) > random.random():
            actual[i:j + 1] = reversed(actual[i:j + 1])
            costo_actual += delta
            if costo_actual < mejor_costo:
                mejor = actual[:]
                mejor_costo = costo_actual

        T *= alfa

    return mejor, mejor_costo


def resolver_tsp(nombre_archivo):
    #Ejecuta todo el proceso del TSP usando Numerical Annealing.
    puntos = leer_puntos(nombre_archivo)
    D = matriz_distancias(puntos)
    inicio, fin = 1, max(puntos.keys())

    ruta_inicial = ruta_vecino_mas_cercano(puntos, D, inicio, fin)
    ruta_inicial = dos_opt_fijo(ruta_inicial, D)

    mejor_ruta, mejor_distancia = ruta_inicial, longitud_ruta(ruta_inicial, D)

    # Probar varias temperaturas iniciales
    for T0 in (50, 100, 150, 200, 300):
        for _ in range(5):
            nueva_ruta, nueva_distancia = numerical_annealing(mejor_ruta, D, T0=T0)
            if nueva_distancia < mejor_distancia:
                mejor_ruta, mejor_distancia = nueva_ruta, nueva_distancia

    return mejor_ruta, mejor_distancia


# ---------------- EJECUCIÓN PRINCIPAL ---------------- #

if __name__ == "__main__":
    archivo = "puntos.txt"  
    mejor_ruta, distancia_total = resolver_tsp(archivo)

    print("\n Mejor ruta encontrada:")
    print(" -> ".join(map(str, mejor_ruta)))
    print(f"\n📏 Distancia total: {distancia_total:.3f} unidades")

    if distancia_total < 385.0:
        print("Cumple el requisito el requisito de menor a 385.00")
    else:
        print("No cumple el requisito de ser menor a 385.00")
