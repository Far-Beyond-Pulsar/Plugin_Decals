//! The decal limit in the scene's join: the decals are packed into as many
//! rows as the project's setting (`project.decals`), and the decal pass draws
//! the buffer it is given.

use decals_component::{DECAL_SETTINGS, decal_limit};
use engine_backend::subsystems::render::helio_renderer::project_settings;
use helio_scene_join::{
    BufferKey, RowJoin, RowJoinKeys, SceneDerivation, SceneDerivationContext, SceneDerivationOutput,
};
use pulsar_settings::project::Watch;

/// The decals' row join, its packed size following the project's limit.
struct LimitedDecalRows {
    join: RowJoin,
    settings: Watch,
}

impl SceneDerivation for LimitedDecalRows {
    fn name(&self) -> &'static str {
        self.join.name()
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        if self.settings.take() {
            let limit = decal_limit(&project_settings::resolved(&DECAL_SETTINGS));
            self.join
                .set_capacity(ctx.device, BufferKey::of("decals"), limit);
        }
        self.join.derive(ctx, encoder)
    }

    fn after_submit(&mut self) {
        self.join.after_submit();
    }
}

/// The decals' scene rows: from source rows to the decal pass's rows, as many
/// as the project allows.
pub(crate) fn derivation(device: &wgpu::Device, keys: RowJoinKeys) -> Box<dyn SceneDerivation> {
    Box::new(LimitedDecalRows {
        join: decals_component::decal_rows(device, keys),
        settings: Watch::new(engine_state::settings::global_config(), DECAL_SETTINGS.key),
    })
}
