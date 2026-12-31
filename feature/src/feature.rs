//! Decals as a feature: the node that projects them into the G-buffer, and
//! what paints them in the surfaces' own shaders in a frame without one.

use helio_feature_api::{pass_node, BuildEnv, Feature, FeatureRegistrar};
use helio_frame_api::surface_change::{RegisterSurfaceChange, SurfaceChanges};
use helio_frame_api::{FrameNode, Phase, Slot};

use crate::bin::{DecalBinPass, DECAL_CHANGE};
use crate::feedback::DecalFeedbackPass;
use crate::DecalPass;

/// Projected decals ([`crate`]).
pub struct DecalFeature;

impl Feature for DecalFeature {
    fn id(&self) -> &'static str {
        "helio.decals"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<DecalPass>();
        registrar.consumes(crate::DECALS);
        registrar.node(
            pass_node(
                "decal",
                "Geometry: Decals",
                "Passes: Lighting",
                "Projects decals into the GBuffer, after every surface is in it.",
                |build| {
                    let (iw, ih) = build.env.internal_size();
                    let pass = DecalPass::new(
                        build.env.device,
                        build.env.queue,
                        build.env.camera_buffer,
                        iw,
                        ih,
                    );
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<crate::DecalPorts>()
            .drawer(Phase::GBuffer, 100),
        );
        registrar.swappable::<DecalBinPass>();
        registrar.swappable::<DecalFeedbackPass>();
        registrar.surface_change(DECAL_CHANGE);
        registrar.node(
            pass_node(
                crate::bin::BIN_NODE,
                "Geometry: Decal Tiles",
                "Passes: Lighting",
                "Finds the decals of each screen tile, for surfaces that are lit as they are drawn: their own shaders paint them.",
                |build| {
                    if painted_as_drawn(build.env) {
                        let pass = DecalBinPass::new(build.env.device);
                        build.graph.add_pass(Box::new(pass));
                    }
                    Ok(())
                },
            )
            .with_ports::<crate::bin::DecalBinPorts>()
            .stands_in_for(DECAL_CHANGE.gbuffer_node)
            .before_phase(Phase::Forward, 100),
        );
        registrar.node(
            pass_node(
                "decal_feedback",
                "Feedback: Decal Textures",
                "Passes: Feedback",
                "Notes which mip of each decal texture the surfaces of a forward frame read (texture streaming's demand). Draws no pixels.",
                |build| {
                    if painted_as_drawn(build.env) {
                        let pass = DecalFeedbackPass::new(build.env.device);
                        build.graph.add_pass(Box::new(pass));
                    }
                    Ok(())
                },
            )
            .with_ports::<crate::feedback::DecalFeedbackPorts>()
            .stands_in_for(DECAL_CHANGE.gbuffer_node)
            .in_slot(Slot::Feedback, 100),
        );
    }
}

/// Whether the surfaces of the graph being built paint their decals themselves.
fn painted_as_drawn(env: &BuildEnv<'_>) -> bool {
    SurfaceChanges::of(env).runs(DECAL_CHANGE.id)
}
