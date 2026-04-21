from PIL import Image
import os

# --- CONFIGURACIÓN ---
input_path = "Baraja_española_completa.png"      # tu imagen
output_folder = "assets/cards"                   # carpeta donde guardar
tile_w, tile_h = 208, 319                        # tamaño de cada trozo
cols, rows = 12, 5                               # columnas y filas

# Crear carpeta si no existe
os.makedirs(output_folder, exist_ok=True)

# Abrir imagen original
img = Image.open(input_path)

# Coinciden con los usados por CardAssets
RANK_NAMES = {
    0: "as", 1: "2", 2: "3", 3: "4", 4: "5",
    5: "6", 6: "7", 7: "sota", 8: "caballo", 9: "rey",
}
SUIT_NAMES = {0: "oros", 1: "copas", 2: "espadas", 3: "bastos"}

# Tu sprite sheet tiene: 4 filas de palos, pero 12 columnas (10 válidas)
# col → rank: 0..9 aprovechando que saltas col=7,8
col_to_rank = {
    0: 0,  # As
    1: 1,  # 2
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    # col 7 y 8 se saltan
    9: 7,   # Sota
    10: 8,  # Caballo
    11: 9,  # Rey
}

print("Generando cartas...")

for row in range(4):  # solo 4 filas reales
    for col in range(cols):
        if col in (7, 8):  # columnas sin carta real
            continue

        # Determinar rank correcto
        rank = col_to_rank[col]
        rank_name = RANK_NAMES[rank]
        suit_name = SUIT_NAMES[row]

        # Coordenadas del recorte
        left   = col * tile_w
        top    = row * tile_h
        right  = left + tile_w
        bottom = top + tile_h

        tile = img.crop((left, top, right, bottom))

        # Nombre EXACTO que busca CardAssets
        filename = f"{rank:02d}_{rank_name}_{suit_name}.png"

        tile.save(os.path.join(output_folder, filename))

print("¡Listo! Todas las cartas han sido generadas con el formato correcto.")