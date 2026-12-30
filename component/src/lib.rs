//! Decals (`pulsar.decals`): the component crate of the plugin that owns
//! decals.
//!
//! - The component ([`component`]): `DecalComponent`, an image or a tint
//!   projected onto the surfaces inside a box at its owner, and its script
//!   method `fade_by`.
//! - Its row ([`DecalSourceRow`]): the decal pass row SceneDB derives from
//!   the authored value, with the albedo image's texture store slot; the
//!   plugin's join builds its world-to-decal transform from the owner
//!   (`helio_pass_decal::scene_rows`).
//! - What the engine runs for them: the plugin's Helio feature
//!   ([`render_features`]: `helio_pass_decal::DecalFeature`, a G-buffer
//!   drawer), its scene rows ([`register_columns`], [`decal_rows`]) and how
//!   a decal takes in a loaded image ([`register_texture_binding`]).
//!
//! This crate registers nothing itself but its types' SceneDB attachments
//! (GPU mirror and clear, handle ledger, script methods): the plugin's root
//! crate (`decals_plugin`) submits the component class and every
//! registration above, in one place.

pub mod component;
#[cfg(feature = "gpu")]
mod lines;
#[cfg(feature = "gpu")]
mod rows;
mod script;

pub use component::*;
#[cfg(feature = "gpu")]
pub use lines::new_decal_guides;
#[cfg(feature = "gpu")]
pub use rows::*;
pub use script::{DecalFade, DecalLife, FADE, surface_rotation};
