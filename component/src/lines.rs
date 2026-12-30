//! The guides an editor viewport draws for the selected decals: the box each
//! projects through and an arrow along the way it projects.

use engine_backend::subsystems::render::EditorLines;
use glam::{DMat4, DVec3};
use helio::WorldVertex;
use pulsar_scenedb::World;
use pulsar_world_registry::pulsar_scene_model::{
    Selected, attachments, hierarchy_transform::world_matrix_of, shown,
};

use crate::DecalComponent;

const BOX_COLOR: [f32; 4] = [1.0, 0.72, 0.16, 0.9];
const ARROW_COLOR: [f32; 4] = [0.35, 0.85, 1.0, 1.0];

/// The guide lines, rebuilt only when what they show changed.
#[derive(Default)]
struct DecalGuides {
    /// Each selected decal's box as last drawn.
    drawn: Vec<(DMat4, [f32; 3])>,
}

impl EditorLines for DecalGuides {
    fn poll(&mut self, world: &World) -> Option<Vec<WorldVertex>> {
        let boxes: Vec<(DMat4, [f32; 3])> =
            attachments::enabled_components::<DecalComponent>(world)
                .into_iter()
                .filter(|(_, owner, _)| {
                    world.get::<Selected>(*owner).is_some() && shown::is_shown(world, *owner)
                })
                .filter_map(|(_, owner, decal)| Some((world_matrix_of(world, owner)?, decal.size)))
                .collect();
        if boxes == self.drawn {
            return None;
        }
        let mut lines = Vec::new();
        for &(model, size) in &boxes {
            guide(&mut lines, model, size);
        }
        self.drawn = boxes;
        Some(lines)
    }
}

/// The twelve edges of the box, and an arrow from outside its +Z face to its
/// middle: a decal is projected along -Z.
fn guide(lines: &mut Vec<WorldVertex>, model: DMat4, size: [f32; 3]) {
    let half = DVec3::new(size[0].into(), size[1].into(), size[2].into()) * 0.5;
    let mut segment = |a: DVec3, b: DVec3, color: [f32; 4]| {
        for local in [a, b] {
            lines.push(WorldVertex {
                position: model.transform_point3(local),
                color,
            });
        }
    };
    let corner = |index: usize| {
        let sign = |bit| if index & bit == 0 { -1.0 } else { 1.0 };
        half * DVec3::new(sign(1), sign(2), sign(4))
    };
    for from in 0..8 {
        for bit in [1, 2, 4] {
            if from & bit == 0 {
                segment(corner(from), corner(from | bit), BOX_COLOR);
            }
        }
    }
    let head = half.x.min(half.y) * 0.25;
    let tip = DVec3::ZERO;
    segment(DVec3::Z * (half.z + half.x.min(half.y)), tip, ARROW_COLOR);
    for side in [DVec3::X, -DVec3::X, DVec3::Y, -DVec3::Y] {
        segment(tip, side * head * 0.5 + DVec3::Z * head, ARROW_COLOR);
    }
}

/// The decals' editor line set, watching `world`.
pub fn new_decal_guides(_world: &World) -> Box<dyn EditorLines> {
    Box::new(DecalGuides::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_guide_is_the_box_and_an_arrow_into_it() {
        let mut lines = Vec::new();
        guide(&mut lines, DMat4::IDENTITY, [2.0, 2.0, 1.0]);
        assert_eq!(lines.len(), (12 + 5) * 2);
        let tail = lines[24].position;
        let tip = lines[25].position;
        assert!(tail.z > 0.5 && tip == DVec3::ZERO, "{tail} {tip}");
    }
}
