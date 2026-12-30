//! A decal as scripts see it, beside its properties and `fade_by`: fading over
//! a time and putting it on a surface.

use glam::{DQuat, DVec3, EulerRot, Vec3};
use pulsar_scenedb::{Entity, World, component_methods};
use pulsar_world_registry::instances::duplicate_instance;
use pulsar_world_registry::pulsar_scene_model::attachments::{self, owner_of};
use pulsar_world_registry::pulsar_scene_model::components::Transform;
use pulsar_world_registry::pulsar_scene_model::hierarchy_transform::{
    local_for_entity, world_matrix_of, world_transform_of,
};
use pulsar_world_registry::pulsar_scene_model::motion::ensure_can_move;
use pulsar_world_registry::pulsar_scene_model::{SceneWorldExt, SpawnObject};
use pulsar_world_registry::{System, SystemContext, systems::COMPONENTS};

use crate::DecalComponent;

/// A fade under way, on the decal's instance. Never saved.
#[derive(Clone, Copy, Debug)]
pub struct DecalFade {
    from: f32,
    to: f32,
    seconds: f32,
    passed: f32,
    /// Take the decal's object away once it has ended.
    remove: bool,
}

impl DecalFade {
    /// The opacity `seconds` later, and whether the fade has ended.
    fn go_on(&mut self, seconds: f32) -> (f32, bool) {
        self.passed += seconds.max(0.0);
        let share = (self.passed / self.seconds).clamp(0.0, 1.0);
        (self.from + (self.to - self.from) * share, share >= 1.0)
    }
}

/// A decal that leaves: it waits, fades to nothing and takes its object with
/// it. Never saved.
#[derive(Clone, Copy, Debug)]
pub struct DecalLife {
    wait: f32,
    fade: f32,
}

impl DecalLife {
    /// The wait `seconds` later; `Some` seconds into the fade once it is over.
    fn go_on(&mut self, seconds: f32) -> Option<f32> {
        self.wait -= seconds.max(0.0);
        (self.wait <= 0.0).then(|| -self.wait)
    }
}

/// Carries the fades on, in a game.
pub const FADE: System = System::new("pulsar.decals.fade", run).after(&[COMPONENTS]);

fn run(ctx: &mut SystemContext<'_>) {
    let seconds = ctx.delta_seconds;
    let world = &mut *ctx.world;
    leave(world, seconds);
    let fading: Vec<(Entity, DecalFade)> = world
        .query::<&DecalFade>()
        .map(|(instance, fade)| (instance, *fade))
        .collect();
    for (instance, mut fade) in fading {
        let (opacity, ended) = fade.go_on(seconds);
        if let Some(mut decal) = world.get_mut::<DecalComponent>(instance) {
            decal.opacity = opacity;
        }
        if ended && fade.remove {
            take_away(world, instance);
        } else if ended {
            world.remove::<DecalFade>(instance);
        } else {
            world.insert(instance, fade);
        }
    }
}

/// Removes a decal that has left: with its object, when that holds nothing
/// else (a spawned one), and alone from an object with more to it.
fn take_away(world: &mut World, instance: Entity) {
    match owner_of(world, instance) {
        Some(object)
            if attachments::instances(world, object).len() == 1
                && world.children_of(Some(object)).is_empty() =>
        {
            world.despawn_tree(object);
        }
        Some(_) => {
            attachments::detach(world, instance);
        }
        None => {
            world.despawn(instance);
        }
    }
}

/// Counts the lives down, and starts the fade of those whose wait is over.
fn leave(world: &mut World, seconds: f32) {
    let living: Vec<(Entity, DecalLife)> = world
        .query::<&DecalLife>()
        .map(|(instance, life)| (instance, *life))
        .collect();
    for (instance, mut life) in living {
        let Some(over) = life.go_on(seconds) else {
            world.insert(instance, life);
            continue;
        };
        world.remove::<DecalLife>(instance);
        let Some(from) = world
            .get::<DecalComponent>(instance)
            .map(|decal| decal.opacity)
        else {
            continue;
        };
        // With no time to fade in, it has ended already. The fade goes on by
        // what the wait overshot, less this step's share, which `run` adds.
        world.insert(
            instance,
            DecalFade {
                from,
                to: 0.0,
                seconds: life.fade.max(f32::EPSILON),
                passed: (over - seconds.max(0.0)).max(-seconds.max(0.0)),
                remove: true,
            },
        );
    }
}

/// The rotation, in a transform's degrees, that lays a decal on a surface whose
/// outward side is `normal`.
pub fn surface_rotation(normal: DVec3) -> [f32; 3] {
    let (y, x, z) = lying_on(normal).to_euler(EulerRot::YXZ);
    [x, y, z].map(|angle| angle.to_degrees() as f32)
}

/// The turn that lays the box's Z along `normal`, the image upright on a wall
/// and, on a floor or ceiling, its top toward -Z.
fn lying_on(normal: DVec3) -> DQuat {
    let z = normal;
    let up = if z.y.abs() > 0.99 {
        DVec3::NEG_Z
    } else {
        DVec3::Y
    };
    let x = up.cross(z).normalize();
    DQuat::from_mat3(&glam::DMat3::from_cols(x, z.cross(x), z))
}

#[component_methods]
impl DecalComponent {
    /// Brings the opacity to `opacity` over `seconds`, in place of any fade
    /// under way. With no time it is set at once.
    #[world_method(category = "Decal")]
    fn fade_to(
        world: &mut World,
        entity: Entity,
        opacity: f32,
        seconds: f32,
    ) -> Result<(), String> {
        let from = world
            .get::<DecalComponent>(entity)
            .ok_or("DecalComponent is missing")?
            .opacity;
        let to = opacity.clamp(0.0, 1.0);
        if seconds > 0.0 {
            world.insert(
                entity,
                DecalFade {
                    from,
                    to,
                    seconds,
                    passed: 0.0,
                    remove: false,
                },
            );
        } else {
            world.remove::<DecalFade>(entity);
            if let Some(mut decal) = world.get_mut::<DecalComponent>(entity) {
                decal.opacity = to;
            }
        }
        Ok(())
    }

    /// Moves the decal's object to `point` and lays the image on the surface
    /// there, whose outward side is `normal`: what a raycast's hit gives. Fails
    /// if the object is not allowed to move.
    #[world_method(category = "Decal")]
    fn place_on(
        world: &mut World,
        entity: Entity,
        point: Vec3,
        normal: Vec3,
    ) -> Result<(), String> {
        let normal = normal
            .as_dvec3()
            .try_normalize()
            .ok_or("the surface's normal has no direction")?;
        let object = owner_of(world, entity).unwrap_or(entity);
        ensure_can_move(world, object)?;
        let mut pose = world_transform_of(world, object).ok_or("the decal has no Transform")?;
        pose.position = point.as_dvec3().to_array();
        pose.rotation = surface_rotation(normal);
        let local = local_for_entity(world, object, pose);
        world
            .get_mut::<Transform>(object)
            .ok_or("the decal has no Transform")?
            .set(local);
        Ok(())
    }

    /// Puts a copy of this decal, on a new object, on the surface at `point`
    /// whose outward side is `normal`: what a raycast's hit gives. With a
    /// `lifetime` above 0 the copy stays that many seconds, then fades over
    /// `fade_seconds` and is removed; at 0 it stays.
    #[world_method(category = "Decal")]
    fn spawn_at(
        world: &mut World,
        entity: Entity,
        point: Vec3,
        normal: Vec3,
        lifetime: f32,
        fade_seconds: f32,
    ) -> Result<(), String> {
        let normal = normal
            .as_dvec3()
            .try_normalize()
            .ok_or("the surface's normal has no direction")?;
        let mut decal = world
            .get::<DecalComponent>(entity)
            .ok_or("DecalComponent is missing")?
            .clone();
        decal.enabled = true;
        let object = owner_of(world, entity).unwrap_or(entity);
        let mut pose = world_transform_of(world, object).ok_or("the decal has no Transform")?;
        pose.position = point.as_dvec3().to_array();
        pose.rotation = surface_rotation(normal);
        let spawned = world
            .spawn_object(SpawnObject::new("Decal").with_transform(pose))
            .map_err(|error| error.to_string())?;
        let copy =
            duplicate_instance(world, entity, spawned, None).map_err(|error| error.to_string())?;
        if let Some(mut value) = world.get_mut::<DecalComponent>(copy) {
            *value = decal;
        }
        if lifetime > 0.0 {
            world.insert(
                copy,
                DecalLife {
                    wait: lifetime,
                    fade: fade_seconds,
                },
            );
        }
        Ok(())
    }

    /// Lets the decal stay `seconds`, then fades it out over `fade_seconds`
    /// and removes it, with its object if that holds nothing else.
    #[world_method(category = "Decal")]
    fn remove_after(
        world: &mut World,
        entity: Entity,
        seconds: f32,
        fade_seconds: f32,
    ) -> Result<(), String> {
        world
            .get::<DecalComponent>(entity)
            .ok_or("DecalComponent is missing")?;
        world.remove::<DecalFade>(entity);
        world.insert(
            entity,
            DecalLife {
                wait: seconds.max(0.0),
                fade: fade_seconds,
            },
        );
        Ok(())
    }

    /// Whether `point` is inside the box the decal projects through.
    #[world_method(pure, category = "Decal")]
    fn contains(world: &World, entity: Entity, point: Vec3) -> Result<bool, String> {
        let size = world
            .get::<DecalComponent>(entity)
            .ok_or("DecalComponent is missing")?
            .size;
        let object = owner_of(world, entity).unwrap_or(entity);
        let at = world_matrix_of(world, object).ok_or("the decal has no Transform")?;
        let local = at.inverse().transform_point3(point.as_dvec3());
        Ok(local
            .abs()
            .cmple(Vec3::from_array(size).as_dvec3() * 0.5)
            .all())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fade_arrives_and_ends() {
        let mut fade = DecalFade {
            from: 1.0,
            to: 0.0,
            seconds: 2.0,
            passed: 0.0,
            remove: false,
        };
        assert_eq!(fade.go_on(0.5), (0.75, false));
        assert_eq!(fade.go_on(5.0), (0.0, true));
    }

    #[test]
    fn a_life_waits_and_then_hands_over_what_it_overshot() {
        let mut life = DecalLife {
            wait: 1.0,
            fade: 2.0,
        };
        assert_eq!(life.go_on(0.75), None);
        assert_eq!(life.go_on(0.5), Some(0.25));
    }

    #[test]
    fn a_decal_lies_along_the_normal_upright() {
        for normal in [DVec3::X, DVec3::Y, DVec3::NEG_Y, DVec3::Z, DVec3::NEG_X] {
            let turn = lying_on(normal);
            assert!((turn * DVec3::Z).abs_diff_eq(normal, 1e-9), "{normal}");
        }
        assert!((lying_on(DVec3::X) * DVec3::Y).abs_diff_eq(DVec3::Y, 1e-9));
        assert!((lying_on(DVec3::Y) * DVec3::Y).abs_diff_eq(DVec3::NEG_Z, 1e-9));
    }
}
