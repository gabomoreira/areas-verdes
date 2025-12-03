import ee
import numpy as np
import matplotlib.pyplot as plt
import geemap
import geopandas as gpd

try:
    ee.Initialize(project='areas-verdes-480116')
    print("Google Earth Engine Initialized!")
except Exception as e:
    print(f"Erro ao inicializar o GEE: {e}")

gdf = gpd.read_file("area.geojson")

primeira_geometria = gdf.geometry.iloc[0]

if primeira_geometria.geom_type == 'Polygon':
    geometry = primeira_geometria
elif primeira_geometria.geom_type == 'MultiPolygon':
    geometry = primeira_geometria.geoms[0]
else:
    raise ValueError(f"Geometria inesperada: {primeira_geometria.geom_type}")

geojson = geometry.__geo_interface__
area_interesse = ee.Geometry(geojson)

print("Área de interesse carregada com sucesso!")
def maskL4578_SR(image):
    cloudShadowBitMask = (1 << 3) | (1 << 5)  
    cloudsBitMask = (1 << 4)

    qa = image.select('QA_PIXEL')
    
    mask = qa.bitwiseAnd(cloudShadowBitMask).eq(0).And(
             qa.bitwiseAnd(cloudsBitMask).eq(0))

    return image.updateMask(mask).select("SR_B.*").divide(10000)

def calcular_area_verde(ano):
    if ano < 2013:
        colecao_id = "LANDSAT/LT05/C02/T1_L2" 
        nir_band = "SR_B4"
        red_band = "SR_B3"
        
    else: 
        colecao_id = "LANDSAT/LC08/C02/T1_L2" 
        nir_band = "SR_B5"
        red_band = "SR_B4"
        
    colecao = (
        ee.ImageCollection(colecao_id)
        .filterBounds(area_interesse)
        .filterDate(f"{ano}-05-01", f"{ano}-10-31")
        .filter(ee.Filter.lt("CLOUD_COVER", 50)) 
    )

    imagem = colecao.sort("CLOUD_COVER").first()
    
    if imagem.getInfo() is None:
        print(f"AVISO: Nenhuma imagem Landsat encontrada para o ano {ano} após o filtro de nuvens (50%) ou janela ampla.")
        return np.nan

    imagem_mascarada = maskL4578_SR(imagem)

    ndvi = imagem_mascarada.expression(
        "(NIR - RED) / (NIR + RED)",
        {
            "NIR": imagem_mascarada.select(nir_band),
            "RED": imagem_mascarada.select(red_band),
        }
    ).rename("NDVI")

    try:
        ndvi_array = geemap.ee_to_numpy(ndvi, region=area_interesse)
    except Exception as e:
        print(f"ERRO ao converter para NumPy no ano {ano}: {e}")
        return np.nan
        
    ndvi_flat = ndvi_array.flatten()
    ndvi_flat = ndvi_flat[~np.isnan(ndvi_flat)]

    limiar = 0.15
    
    if ndvi_flat.size == 0:
        return 0.0
        
    area_verde = np.sum(ndvi_flat > limiar)
    total_pixels = ndvi_flat.size
    porcentagem = (area_verde / total_pixels) * 100

    plt.figure(figsize=(6, 6))
    plt.imshow(ndvi_array, cmap="YlGn", vmin=-0.5, vmax=0.9) 
    plt.colorbar(label="NDVI")
    plt.title(f"NDVI – Ano {ano}")
    plt.axis("off")
    plt.show()

    return porcentagem

anos = [1990, 2000, 2010, 2024]
resultados = {}

for ano in anos:
    print(f"Processando ano {ano}...")
    resultados[ano] = calcular_area_verde(ano)
    print(f"Área verde em {ano}: {resultados[ano]:.2f}%\n")

import pandas as pd

resultados_series = pd.Series(resultados)
resultados_validos = resultados_series.dropna()

plt.figure(figsize=(8, 5))
plt.plot(resultados_validos.index, resultados_validos.values, marker="o", linewidth=2)
plt.xlabel("Ano")
plt.ylabel("Porcentagem de Área Verde (%)")
plt.title("Evolução Histórica da Área Verde na parte baixa de Maceió, MT (1990-2024)") 
plt.grid(True)
plt.show()