# Decals

Project pictures onto surfaces, such as bullet holes, cracks and stickers.

## Getting started

Open the **Create** menu and choose **Decal**. It projects downward.

## What you need

Pulsar. The plugin comes with the engine and is on by default, so there is nothing to install. A project can turn it off in its `Pulsar.toml`:

```toml
[plugins]
"pulsar.decals" = false
```

## Placing and sizing

**Decal** in the Create menu adds a decal that projects downward. In Level Edit, the handles on the faces of the selected
decal's box size it about its middle. A selected decal shows its box and an arrow along the way it projects, in any
mode.

In scripts, `spawn_at` puts a copy of a decal on a raycast's hit, optionally with a lifetime after which it fades out
and is removed, and `remove_after` does the same to a decal that is already there.

## What takes a decal

A decal paints every surface its box reaches, except an object that says it takes none: `receives_decals`
(on by default) of a static or skeletal mesh, of an instance set and of a foliage volume. Their rows carry
`helio_mesh_api::INSTANCE_FLAG_NO_DECALS`, each G-buffer drawer writes it as the surface's
`SURFACE_FLAG_NO_OVERLAYS`, and `decal_collect.wgsl` leaves such a pixel as it is. Grass and voxel terrain have
no such choice yet: they take decals.

## Overlaps and small decals

Where decals overlap, the one with the higher `sort_order` (-128 to 127, default 0) lies on top; equal orders
keep row order. The rows are put in that order by a
counting sort on the GPU each frame, before the tiles are filled (`cs_sort_*` in `decal_collect.wgsl`; new, not
yet verified by a run). A decal with a `fade_screen_size` above 0 is left out while the diameter of its box's bounding
sphere spans less than that share of the view's height, and fades in up to twice it (default 0: never left out).

## For developers

`pulsar.decals` ("Decals") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/decals`.

### What it owns

Every object kind is a plugin. A plugin owns its SceneDB components (their
data and scriptable methods; the editor calls the same methods scripts do),
the contracts other kinds read (its `api` crate: graph keys, row ABIs, WGSL
snippets), the Helio feature that renders it (passes, scene derivations,
settings), its file formats and its editor UI. Helio knows no object kind,
and other kinds meet this one only through frame contracts, extension points,
draw phases and api crates.

| Crate | Path | What |
|---|---|---|
| `decals_component` | `component/` | Decals (pulsar.decals): the decal component, its rows, image binding and scene rows, and the plugin's Helio feature set |
| `decals_plugin` | `.` | Decals (`pulsar.decals`): the plugin's root crate, the one place it registers everything it contributes (runtime registrations always, the editor's with `editor`) |
| `decals-examples` | `examples/` | The decals plugin's standalone hosts on Helio: the indoor cathedral with decals |
| `helio-pass-decal` | `feature/` | Helio render pass: decal projection (bullet holes, cracks, stickers) |

The root crate (`decals_plugin`, this directory's package) is the one place
the plugin registers what it contributes: its component classes, every
registration that names an origin (`pulsar_plugins::origin!()`) and the
descriptor. The other crates hold the code and register nothing but their
types' own attachments, so `src/runtime.rs` lists everything the plugin
brings (`src/editor.rs` the editor's). The plugin's
integration tests (`tests/`) link the root, as a game does.

- **Runtime module** (what a game built for a project links): `decals_plugin`.
- **Editor module** (what the editor links in addition): `decals_plugin` with its
  `editor` feature (the Add menu's Decal and the handles of a selected decal).
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Reads other kinds through**: `helio-mats` (materials).
- **Its standalone hosts also compose**: `helio-pass-gi` (gi); `helio-light-api, helio-light-host` (lights); `helio-mats` (materials); `helio-mesh-api, helio-mesh-host, helio-pass-forward-lit` (meshes); `helio-pass-sky` (sky) (demos and GPU tests
  draw a whole scene; the plugin itself does not depend on these).

### Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p decals_plugin -p decals_component --features decals_plugin/editor -p decals-examples -p helio-pass-decal --tests
cargo test -p decals_plugin -p decals_component -p helio-pass-decal
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/decals` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`.agents/CRATES.md`, "Submodule pins").

### Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `.agents/PLUGIN_SYSTEM.md` and `.agents/CRATES.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/decals`).

### License

MPL-2.0, as the rest of Pulsar (`LICENSE`).
