# Blender exporter

`export_scene.py` writes a Blender scene as a folder that Reevee renders. How to use it: [docs/BLENDER.md](../docs/BLENDER.md).

| File | What it does |
|---|---|
| `export_scene.py` | the command: frames, objects, lights, camera, report |
| `rv_nodes.py` | node trees to material graphs |
| `rv_materials.py` | the scene's images as files |
| `rv_geometry.py` | meshes |
| `rv_world.py` | sky and colour management |
| `tests/make_scenes.py` | builds the five test scenes |

## Licence

GPL-3.0-or-later, see [LICENSE](LICENSE), because these scripts use Blender's Python interface. The rest of the repository is under
the MIT licence. The exporter hands over files only and shares no code with the renderer.
