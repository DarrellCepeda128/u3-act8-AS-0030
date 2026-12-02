import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
# Cepeda Darrell NC 0030    Fecha 2/12/2026
# 1. Crear carpeta 'datos' y generar el dataset del Ejercicio No. 10
os.makedirs("datos", exist_ok=True)

datos_inventario = {
    "SKU_ID": [f"SKU-{i:03d}" for i in range(1, 13)],
    "Unidades_Vendidas_Mes": [500, 550, 480, 520, 15, 20, 12, 18, 120, 135, 110, 125],
    "Margen_Ganancia_Pct": [10, 12, 9, 11, 55, 60, 58, 62, 28, 30, 25, 32],
    "Pasillo": [
        "Abarrotes", "Bebidas", "Lácteos", "Abarrotes",
        "Electrónica", "Joyería", "Relojes", "Electrónica",
        "Ferretería", "Jardín", "Hogar", "Ferretería"
    ]
}

df = pd.DataFrame(datos_inventario)
df.to_csv("datos/inventario_productos.csv", index=False)

print("--- 1. DATOS ORIGINALES DEL INVENTARIO (LISTA NO. 10) ---")
print(df.to_string(index=False))

# 2. Preprocesamiento y escalado de variables numéricas
X = df[["Unidades_Vendidas_Mes", "Margen_Ganancia_Pct"]]
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 3. Entrenamiento del modelo K-Means (3 segmentos de inventario)
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

# 4. Asignación dinámica de recomendaciones según el centroide de cada clúster
centroides = pd.DataFrame(
    scaler.inverse_transform(modelo_kmeans.cluster_centers_),
    columns=["Unidades", "Margen"]
)

recomendaciones_por_cluster = {}
for cluster_id, fila in centroides.iterrows():
    if fila["Unidades"] > 300:
        recomendaciones_por_cluster[cluster_id] = "Alta Rotación / Bajo Margen -> Reabastecimiento automático y cabecera de pasillo"
    elif fila["Margen"] > 45:
        recomendaciones_por_cluster[cluster_id] = "Baja Rotación / Alto Margen -> Exhibición VIP, seguridad y venta cruzada"
    else:
        recomendaciones_por_cluster[cluster_id] = "Rotación y Margen Medio -> Promociones de temporada y paquetes combo"

df["Estrategia_Recomendada"] = df["Segmento"].map(recomendaciones_por_cluster)

print("\n--- 2. PRODUCTOS SEGMENTADOS Y ESTRATEGIA RECOMENDADA ---")
for _, fila in df.iterrows():
    print(
        f"{fila['SKU_ID']} ({fila['Pasillo']}) | Ventas: {fila['Unidades_Vendidas_Mes']} u. | "
        f"Margen: {fila['Margen_Ganancia_Pct']}% -> Grupo {fila['Segmento']}: {fila['Estrategia_Recomendada']}"
    )

# 5. Visualización gráfica de los clústeres
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Unidades_Vendidas_Mes",
    y="Margen_Ganancia_Pct",
    hue="Segmento",
    style="Segmento",
    palette="viridis",
    s=160
)

for _, fila in df.iterrows():
    plt.text(
        fila["Unidades_Vendidas_Mes"] + 8,
        fila["Margen_Ganancia_Pct"],
        fila["SKU_ID"],
        fontsize=8.5
    )

plt.title("Segmentación de Inventario por Rotación y Margen (K-Means) Cepeda Darrell 0030", fontsize=13)
plt.xlabel("Unidades Vendidas al Mes", fontsize=11)
plt.ylabel("Margen de Ganancia (%)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("datos/grafica_clusters_0777.png", dpi=150)
plt.show()

print("Programa ejecutado por Cepeda Darrell NC 0030")