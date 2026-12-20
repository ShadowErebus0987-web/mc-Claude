"""Packs dark_angel.mcstructure into a Bedrock behavior pack (.mcpack) with helper functions."""
import json
import zipfile

MANIFEST = {
    "format_version": 2,
    "header": {
        "name": "Dark Angel Statue",
        "description": "Use /function dark_angel/area, wait 5 seconds, then /function dark_angel/place",
        "uuid": "6f1d2b5e-8c43-4b7a-9e21-3a5f0c9d7b12",
        "version": [1, 0, 0],
        "min_engine_version": [1, 21, 60],
    },
    "modules": [{"type": "data", "uuid": "b3e8a4c1-2d7f-4f60-8a95-71c2e6d40f3a", "version": [1, 0, 0]}],
}
# Statue is 253 x 238 x 89; its centre sits 126 blocks along x from its corner.
# It is loaded 10 blocks south (+z) of the player, facing the player (north).
FUNCS = {
    # two areas because one ticking area may hold at most 100 chunks
    "area": ["tickingarea add ~-130 ~ ~8 ~0 ~ ~102 dark_angel_a",
             "tickingarea add ~1 ~ ~8 ~130 ~ ~102 dark_angel_b"],
    "place": ["structure load dark_angel:statue ~-126 ~ ~10 0_degrees none layer_by_layer 60"],
    "cleanup": ["tickingarea remove dark_angel_a", "tickingarea remove dark_angel_b"],
}

with zipfile.ZipFile("Dark_Angel.mcpack", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.writestr("manifest.json", json.dumps(MANIFEST, indent=2))
    z.write("dark_angel.mcstructure", "structures/dark_angel/statue.mcstructure")
    for name, lines in FUNCS.items():
        z.writestr(f"functions/dark_angel/{name}.mcfunction", "\n".join(lines) + "\n")
print("wrote Dark_Angel.mcpack")
