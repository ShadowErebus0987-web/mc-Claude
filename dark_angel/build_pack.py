"""Packs dark_angel.mcstructure into a Bedrock behavior pack (.mcpack) with helper functions."""
import json
import uuid
import zipfile

# Raise this for every pack that is sent out: Bedrock ignores a pack whose UUID and version it already has.
BUILD = 5
NS = f"angel{BUILD}"  # own function and structure names too, so an older pack still in the world cannot answer

MANIFEST = {
    "format_version": 2,
    "header": {
        "name": f"Dark Angel V{BUILD}",
        "description": f"Use /function {NS}/area, wait 5 seconds, then /function {NS}/place",
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"dark-angel-header-{BUILD}")),
        "version": [BUILD, 0, 0],
        "min_engine_version": [1, 21, 60],
    },
    "modules": [{"type": "data", "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"dark-angel-module-{BUILD}")), "version": [BUILD, 0, 0]}],
}
# Statue is 255 x 228 x 89; its centre sits 127 blocks along x from its corner.
# It is loaded 10 blocks south (+z) of the player, facing the player (north).
FUNCS = {
    # two areas because one ticking area may hold at most 100 chunks
    "area": ["tickingarea remove dark_angel_a", "tickingarea remove dark_angel_b",  # left over from older packs
             f"tickingarea add ~-132 ~ ~8 ~0 ~ ~102 {NS}_a",
             f"tickingarea add ~1 ~ ~8 ~132 ~ ~102 {NS}_b"],
    "place": [f"structure load {NS}:statue ~-127 ~ ~10 0_degrees none layer_by_layer 60"],
    "cleanup": [f"tickingarea remove {NS}_a", f"tickingarea remove {NS}_b"],
}

with zipfile.ZipFile(f"Dark_Angel_V{BUILD}.mcpack", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.writestr("manifest.json", json.dumps(MANIFEST, indent=2))
    z.write("dark_angel.mcstructure", f"structures/{NS}/statue.mcstructure")
    for name, lines in FUNCS.items():
        z.writestr(f"functions/{NS}/{name}.mcfunction", "\n".join(lines) + "\n")
print(f"wrote Dark_Angel_V{BUILD}.mcpack")
