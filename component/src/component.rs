//! A decal: an image or a tint projected onto the surfaces inside a box
//! (Pulsar-Native #1058).
//!
//! The box is centred on the owner and oriented by it; `size` is its full
//! extent in the owner's space before the owner's scale. The decal projects
//! along the box's local Z: local X and Y span the image, local Z its depth.
//!
//! The box ends in a hard cut. `depth_fade` lets the decal fade out toward its
//! two end faces instead, for boxes that end on or near what is seen.
//!
//! A surface that stands steeply to the image shows it smeared, as a floor's
//! stain down a wall inside the box. `max_angle` leaves such surfaces out.
//!
//! An authored decal is permanent: its row's fade time is zero, so it never
//! disappears on its own. How it disappears is up to scripts, through its
//! opacity: the `opacity` property (`DecalComponent::get_opacity` /
//! `set_opacity`) and the `fade_by` method (`DecalComponent::fade_by(decal,
//! amount)`, which lowers it and returns what is left), e.g. a little every
//! tick.
//!
//! SceneDB derives a [`DecalSourceRow`](crate::DecalSourceRow) from the authored
//! value; the environment join places it as the decal pass's
//! `helio_pass_decal::DecalRow` row in `"decals"`, its world-to-decal
//! transform built from the owner's transform on the GPU.

use engine_class_derive::{engine_class, world_component};
use pulsar_reflection::Reflectable;
use serde::{Deserialize, Serialize};

/// The class name scripts and level files use.
pub const DECAL_CLASS_NAME: &str = "DecalComponent";

/// How a decal combines with the surface under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum DecalBlend {
    /// Over the surface, by its opacity.
    AlphaBlend,
    /// Added to the surface.
    Additive,
    /// Multiplied with the surface (darkens: dirt, burns).
    Multiply,
}

impl Default for DecalBlend {
    fn default() -> Self {
        Self::AlphaBlend
    }
}

/// What a decal changes on the surface under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum DecalLayers {
    /// The surface colour (and normal, from a normal map).
    Albedo,
    /// Emitted light only: the decal glows in its tint.
    Emissive,
    /// Colour, emission and roughness.
    All,
    /// Colour (and normal, from a normal map) and roughness: the decal gives
    /// the surface its own `roughness`, as wet stains and leaks do.
    ColorRoughness,
}

impl Default for DecalLayers {
    fn default() -> Self {
        Self::Albedo
    }
}

#[engine_class(
    category = "Rendering",
    version = 2,
    clone,
    debug,
    serialize,
    deserialize
)]
#[category("Decal", category_color = "#C7853B")]
#[serde(default)]
pub struct DecalComponent {
    #[property(category = "Decal")]
    pub enabled: bool,
    /// Full extent of the projection box in the owner's space: X and Y span
    /// the image, Z is how deep it reaches.
    #[property(min = 0.0, max = 100000.0, step = 0.1, category = "Decal")]
    pub size: [f32; 3],
    /// Tint, multiplied with the image (or the colour without one).
    #[property(category = "Decal")]
    pub color: [f32; 3],
    /// 0 invisible, 1 fully applied. Scripts fade a decal out with it.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Decal")]
    pub opacity: f32,
    /// How much of the box's half depth the decal fades over toward its two end
    /// faces. 0: opaque up to the faces, where a surface that crosses one shows
    /// a hard line; 0.25: the outer quarter fades to nothing.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Decal")]
    pub depth_fade: f32,
    /// The angle between a surface and the image, in degrees, from which the
    /// surface shows nothing of the decal. It fades over the 15 degrees before.
    /// 80 keeps a floor's stain off the walls beside it; 90: every surface
    /// shows it, smeared where it stands steeply.
    #[property(min = 0.0, max = 90.0, step = 1.0, category = "Decal")]
    #[added(in = 2)]
    pub max_angle: f32,
    /// Which decal lies on top where decals overlap: the higher order. Equal
    /// orders keep the order they are drawn in. Held within -128 to 127.
    #[property(min = -128, max = 127, category = "Decal")]
    pub sort_order: i32,
    /// The size on screen under which the decal is left out: the diameter of
    /// its box's bounding sphere as a share of the view's height. It fades in
    /// from there to twice the value. 0: never left out.
    #[property(min = 0.0, max = 1.0, step = 0.001, category = "Decal")]
    pub fade_screen_size: f32,
    /// Image to project (project-relative path); its alpha is the decal's
    /// shape. Empty: the tint alone, over the whole box.
    #[property(category = "Decal")]
    pub albedo_texture: helio_component::asset_paths::TexturePath,
    /// Hold the image compressed in video memory (see
    /// `helio_component::texture_options`).
    #[property(category = "Decal")]
    pub texture_compressed: bool,
    /// The largest side, in texels, the GPU holds the image at; 0 for no
    /// limit of this component's own.
    #[property(min = 0, max = 16384, category = "Decal")]
    pub texture_max_size: i32,
    /// The roughness the decal gives the surface under it, where `layers`
    /// writes roughness (`All` or `ColorRoughness`): 0 mirror, 1 matte.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Decal")]
    pub roughness: f32,
    /// Image whose green channel scales `roughness` across the decal
    /// (project-relative path). Empty: `roughness` over the whole decal.
    #[property(category = "Decal")]
    pub roughness_texture: helio_component::asset_paths::TexturePath,
    #[property(category = "Decal")]
    pub blend: DecalBlend,
    #[property(category = "Decal")]
    pub layers: DecalLayers,
    /// The image `albedo_texture` names, as the world loaded it (a texture
    /// asset, `helio_component::texture_assets`). Never authored.
    #[serde(skip)]
    pub albedo_image: helio_component::texture_assets::BoundTexture,
    /// The image `roughness_texture` names, as loaded. Never authored.
    #[serde(skip)]
    pub roughness_image: helio_component::texture_assets::BoundTexture,
}

/// The project settings new components of this kind take their texture
/// choice from.
pub const TEXTURE_SETTINGS_OWNER: &str = "decal_textures";

/// Registers [`TEXTURE_SETTINGS_OWNER`] (the plugin root submits it).
pub fn register_texture_settings(cfg: &'static engine_state::settings::ConfigManager) {
    helio_component::texture_options::register_settings(
        cfg,
        TEXTURE_SETTINGS_OWNER,
        "Decal Textures",
        "decals",
    );
}

/// Gives a new component the project's texture choice (the plugin root
/// submits it as a `NewComponentRegistration`).
pub fn seed_new(value: &mut dyn std::any::Any) {
    if let Some(component) = value.downcast_mut::<DecalComponent>() {
        let options =
            helio_component::texture_options::TextureOptions::from_project(TEXTURE_SETTINGS_OWNER);
        component.texture_compressed = options.compressed;
        component.texture_max_size = options.max_size as i32;
    }
}

impl DecalComponent {
    /// How this component wants its images held.
    pub fn texture_options(&self) -> helio_component::texture_options::TextureOptions {
        helio_component::texture_options::TextureOptions::new(
            self.texture_compressed,
            self.texture_max_size,
        )
    }
}

impl Default for DecalComponent {
    fn default() -> Self {
        Self {
            texture_compressed: true,
            texture_max_size: 0,
            enabled: true,
            size: [1.0, 1.0, 1.0],
            color: [1.0, 1.0, 1.0],
            opacity: 1.0,
            depth_fade: 0.0,
            max_angle: 90.0,
            sort_order: 0,
            fade_screen_size: 0.0,
            albedo_texture: Default::default(),
            roughness: 0.5,
            roughness_texture: Default::default(),
            blend: DecalBlend::AlphaBlend,
            layers: DecalLayers::Albedo,
            albedo_image: Default::default(),
            roughness_image: Default::default(),
        }
    }
}

impl DecalComponent {
    /// The decal pass row in the owner's space, with its textures at
    /// `albedo_slot` and `roughness_slot` (`u32::MAX`: none): every field but the transform,
    /// which the environment join builds from the owner. Permanent: its fade
    /// time is zero. Opacity is the colour's alpha, zero while disabled.
    #[cfg(feature = "gpu")]
    pub fn to_row(&self, albedo_slot: u32, roughness_slot: u32) -> helio_pass_decal::DecalRow {
        let opacity = if self.enabled {
            self.opacity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        helio_pass_decal::DecalRow {
            transform: [0.0; 16],
            color: [self.color[0], self.color[1], self.color[2], opacity],
            albedo_texture_index: albedo_slot,
            normal_texture_index: u32::MAX,
            roughness_texture_index: roughness_slot,
            roughness: self.roughness.clamp(0.0, 1.0),
            blend_mode: match self.blend {
                DecalBlend::AlphaBlend => helio_pass_decal::DecalBlendMode::AlphaBlend,
                DecalBlend::Additive => helio_pass_decal::DecalBlendMode::Additive,
                DecalBlend::Multiply => helio_pass_decal::DecalBlendMode::Multiply,
            } as u32,
            decal_type: match self.layers {
                DecalLayers::Albedo => helio_pass_decal::DecalType::AlbedoNormal,
                DecalLayers::Emissive => helio_pass_decal::DecalType::Emissive,
                DecalLayers::All => helio_pass_decal::DecalType::All,
                DecalLayers::ColorRoughness => helio_pass_decal::DecalType::AlbedoRoughness,
            } as u32,
            fade_time: 0.0,
            fade_start_delay: 0.0,
            age: 0.0,
            facing: helio_pass_decal::facing(true, self.max_angle),
            depth_fade: self.depth_fade.clamp(0.0, 1.0),
            order_limit: helio_pass_decal::order_limit(self.sort_order, self.fade_screen_size),
        }
    }

    /// Lower the opacity by `amount` (clamped to 0..1) and return what is
    /// left: a script fading a decal out calls it every tick.
    pub fn fade_by(&mut self, amount: f32) -> f32 {
        self.opacity = (self.opacity - amount).clamp(0.0, 1.0);
        self.opacity
    }
}

#[world_component]
impl DecalComponent {}

/// The world counts the images `albedo_texture` and `roughness_texture` name
/// as references of the decal, whatever wrote the value, and binds them when
/// they load.
fn collect_decal_handles(value: *const (), out: &mut Vec<pulsar_scenedb::handle_ledger::HandleId>) {
    // SAFETY: SceneDB reaches this only through `DecalComponent`'s own
    // `ComponentId`, with a pointer to a live value.
    let decal = unsafe { &*(value as *const DecalComponent) };
    helio_component::texture_assets::collect_texture(&decal.albedo_texture, out);
    helio_component::texture_assets::collect_data_texture(&decal.roughness_texture, out);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::handle_ledger::HandleLedgerRegistration {
        component_id: pulsar_scenedb::component_id::<DecalComponent>,
        collect_from_value: collect_decal_handles,
    }
}

/// How a decal takes in a loaded (or failed) image: its albedo's or its
/// roughness's.
pub fn bind_decal_texture(decal: &mut DecalComponent, view: &pulsar_scenedb::AssetView) {
    helio_component::texture_assets::bind_texture(
        &mut decal.albedo_image,
        &decal.albedo_texture,
        view,
        "decal",
    );
    helio_component::texture_assets::bind_texture(
        &mut decal.roughness_image,
        &decal.roughness_texture,
        view,
        "decal roughness",
    );
}

/// The decal's script methods (beside its property accessors, such as
/// `DecalComponent::set_opacity`).
fn decal_methods() -> Vec<pulsar_reflection::MethodMetadata> {
    use pulsar_reflection::{
        EngineClass, MethodFlags, MethodMetadata, MethodParameter, MethodReturnType,
        RUNTIME_TYPE_REGISTRY,
    };
    let Some(f32_info) = RUNTIME_TYPE_REGISTRY.get::<f32>() else {
        return Vec::new();
    };
    vec![MethodMetadata {
        name: "fade_by",
        display_name: "Fade By".into(),
        category: Some("Decal"),
        params: vec![MethodParameter {
            name: "amount",
            type_info: f32_info,
        }],
        return_type: Some(MethodReturnType {
            type_info: f32_info,
        }),
        flags: MethodFlags::NONE,
        caller: Box::new(
            |instance: &mut dyn EngineClass, args: Vec<Box<dyn std::any::Any>>| {
                let amount = *args.first()?.downcast_ref::<f32>()?;
                let decal = instance.as_any_mut().downcast_mut::<DecalComponent>()?;
                Some(Box::new(decal.fade_by(amount)))
            },
        ),
    }]
}

pulsar_reflection::inventory::submit! {
    pulsar_reflection::ComponentMethodRegistration {
        class_name: DECAL_CLASS_NAME,
        methods: decal_methods,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulsar_reflection::EngineClass;

    #[cfg(feature = "gpu")]
    #[test]
    fn an_authored_decal_is_permanent_and_carries_its_opacity() {
        let mut decal = DecalComponent {
            color: [0.0, 0.0, 1.0],
            opacity: 0.25,
            depth_fade: 2.0,
            ..Default::default()
        };
        let row = decal.to_row(u32::MAX, u32::MAX);
        assert_eq!(row.fade_time, 0.0);
        assert_eq!(row.color, [0.0, 0.0, 1.0, 0.25]);
        assert_eq!(row.albedo_texture_index, u32::MAX);
        assert_eq!(row.depth_fade, 1.0, "a share of the half depth");
        assert_eq!(
            DecalComponent::default()
                .to_row(u32::MAX, u32::MAX)
                .depth_fade,
            0.0
        );
        // Every surface by default, and the cosine of a limit.
        assert_eq!(row.facing, 1);
        decal.max_angle = 60.0;
        let facing = decal.to_row(u32::MAX, u32::MAX).facing;
        assert_eq!(facing & 1, 1);
        assert!((facing >> 16).abs_diff(32768) <= 1, "half of 65535");
        decal.enabled = false;
        assert_eq!(decal.to_row(u32::MAX, u32::MAX).color[3], 0.0);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn a_colour_and_roughness_decal_writes_its_roughness() {
        let decal = DecalComponent {
            layers: DecalLayers::ColorRoughness,
            roughness: 1.5,
            ..Default::default()
        };
        let row = decal.to_row(u32::MAX, 7);
        assert_eq!(
            row.decal_type,
            helio_pass_decal::DecalType::AlbedoRoughness as u32
        );
        assert_eq!(row.roughness, 1.0);
        assert_eq!(row.roughness_texture_index, 7);
        assert_eq!(DecalComponent::default().to_row(0, 0).roughness, 0.5);
    }

    #[test]
    fn fade_by_is_a_script_method_that_lowers_the_opacity() {
        let methods = <DecalComponent as EngineClass>::get_methods();
        let fade = methods
            .iter()
            .find(|method| method.name == "fade_by")
            .expect("fade_by is registered");
        let mut decal = DecalComponent::default();
        let left = (fade.caller)(&mut decal, vec![Box::new(0.75f32)]).unwrap();
        assert_eq!(*left.downcast_ref::<f32>().unwrap(), 0.25);
        assert_eq!(decal.opacity, 0.25);
        decal.fade_by(1.0);
        assert_eq!(decal.opacity, 0.0);
    }
}
