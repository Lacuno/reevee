# The Blender add-on

`reevee_addon/` makes Reevee a render engine in Blender. How to install and use it: [docs/BLENDER.md](../docs/BLENDER.md).
It saves a copy of the open file, reads it in a second Blender with the scripts in `exporter/`, starts the Reevee program and
hands its pictures to Blender.

Build the zip yourself (Blender 5.2 in `/Applications`):

```
sh tools/build_dist.sh
zsh addon/build_zip.sh
```

The zip is then in `target/addon/`. `sign_and_notarize.sh` is for handing it on to others: it needs an Apple developer account.

## Licence

GPL-3.0-or-later, the text is in [exporter/LICENSE](../exporter/LICENSE), because the add-on uses Blender's Python interface. The Reevee
program is a separate program under the MIT licence.
