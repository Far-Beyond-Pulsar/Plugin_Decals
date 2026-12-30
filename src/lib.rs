//! Decals (`pulsar.decals`): the plugin's root crate, the one place the
//! plugin registers everything it contributes.
//!
//! The plugin's other crates hold the code: `helio-pass-decal` (the feature:
//! the decal drawer after the G-buffer's and the join that places decals in
//! their owners' boxes) and `decals_component` (the SceneDB component, its
//! row, its image binding and its script method). Neither registers a
//! contribution; this crate imports them and registers them
//! through its [`build`], so
//! this file and the module below are the whole list of what the plugin
//! brings:
//!
//! - [`runtime`]: what a game links. The component class, the Helio feature,
//!   the scene rows and the texture binding.
//! - `editor` (with the `editor` feature): what the editor adds. The Decals
//!   tool mode (click a surface to place, drag the box's handles to size).
//!
//! Every registration names this crate as its origin
//! (`p.origin()`), so the plugin gate skips all of them while
//! a project disables the plugin, and the plugin catalog lists them under
//! `pulsar.decals`. Other plugins never depend on this crate; hosts reach it
//! through the installed set or a generated game, a game without the
//! `editor` feature.

// The plugin's descriptor (`pulsar-plugin.toml`): linking this crate installs
// the plugin; a project enables it or not (`pulsar_plugins`).
pulsar_plugins::installed!("pulsar-plugin.toml", build);

// This root's text (`locales/`).
#[cfg(feature = "editor")]
rust_i18n::i18n!("locales", fallback = "en");

/// Everything the plugin registers.
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The property categories, translated where shown (`locales/`).
    #[cfg(feature = "editor")]
    pulsar_plugins::translations!(p);
    // The icon the editor shows beside this plugin (Extensions window).
    #[cfg(feature = "editor")]
    p.add(pulsar_plugins::PluginIcon {
        origin: p.origin(),
        format: pulsar_plugins::IconFormat::Png,
        bytes: include_bytes!("../icon.png"),
    });
    runtime::build(p);
    #[cfg(feature = "editor")]
    editor::build(p);
}

pub use decals_component;

#[cfg(feature = "editor")]
mod editor;
#[cfg(feature = "gpu")]
mod limit;
pub mod runtime;

// The plugin as a library of its own, loaded by the editor from `plugins/editor`
// (`cargo build -p <this package> --release --features dll`).
#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();
