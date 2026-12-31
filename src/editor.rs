//! What the decals plugin adds to the level editor: the Decals tool mode. A
//! click on a surface puts a decal there, projecting into it; the selected
//! decal has a handle on each face of its box, dragged to size it.

use engine_backend::scene::hierarchy_transform::world_transform_of;
use engine_backend::scene::pick::Surfaces;
use engine_backend::scene::{SceneWorldExt, attachments};
use engine_backend::subsystems::render::helio_renderer::SceneInteraction;
use glam::{DQuat, DVec3, EulerRot};
use gpui::MouseButton;
use pulsar_scenedb::{Entity, World};
use ui_level_editor::commands::{SceneCommand, TypedComponent, execute_command};
use ui_level_editor::extend::ToolModeRegistration;
use ui_level_editor::extend::handles::{
    self, AxisDrag, BoxShape, Face, HandleTarget, HandleValue, PropertyDrag, View,
};
use ui_level_editor::scene_edit::{ObjectType, SceneObjectData, Transform};
use ui_level_editor::tool_modes::EditorCommand;
use ui_level_editor::{
    LevelEditorState, PointerKind, StatusReadout, ToolMode, ToolModeContext, ToolModeId,
    ToolOverlay, ToolPointerEvent, ToolPointerResult,
};

use decals_component::{DECAL_CLASS_NAME, DecalComponent, surface_rotation};

const DECAL_MODE: ToolModeId = ToolModeId("decals.place");
const HANDLE_COLOR: [f32; 4] = [1.0, 0.72, 0.16, 1.0];
/// The smallest side a handle leaves a box.
const LEAST_SIZE: f32 = 0.01;

/// Everything the plugin registers for the editor.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(ToolModeRegistration {
        origin: p.origin(),
        id: "decals.place",
        order: 40,
        make: || Box::new(DecalMode),
    });
}

/// A handle being dragged.
#[derive(Clone)]
struct Sizing {
    property: PropertyDrag,
    axis: AxisDrag,
    face: Face,
    size: [f32; 3],
    scale: [f32; 3],
}

/// The mode's state.
#[derive(Clone, Default)]
struct DecalTool {
    sizing: Option<Sizing>,
}

ui_level_editor::plugin_state!(DecalTool);

/// The selected object's decal: where it is, its box and what a drag writes to.
struct Picked {
    target: HandleTarget,
    component: DecalComponent,
    shape: BoxShape,
    scale: [f32; 3],
}

fn decal_of(world: &World, owner: Entity) -> Option<(usize, DecalComponent)> {
    attachments::instances(world, owner)
        .into_iter()
        .enumerate()
        .find_map(|(index, instance)| Some((index, world.get::<DecalComponent>(instance)?.clone())))
}

/// The selected decal; none while its object is locked or hidden.
fn selected(state: &LevelEditorState) -> Option<Picked> {
    let object_id = state.scene.selected_object()?;
    let object = state.scene.get_selected_object()?;
    if object.locked || !object.visible {
        return None;
    }
    let world = state.scene.world();
    let owner = world.entity_for(&object_id)?;
    let (index, component) = decal_of(&world, owner)?;
    let pose = world_transform_of(&world, owner)?;
    let [x, y, z] = pose.rotation.map(|degrees| f64::from(degrees).to_radians());
    let scale = pose.scale.map(f32::abs);
    let half = DVec3::from_array([0, 1, 2].map(|i| f64::from(component.size[i] * scale[i]) * 0.5));
    Some(Picked {
        target: HandleTarget {
            object_id,
            index,
            class: DECAL_CLASS_NAME,
        },
        component,
        shape: BoxShape {
            center: DVec3::from_array(pose.position),
            rotation: DQuat::from_euler(EulerRot::YXZ, y, x, z),
            half,
        },
        scale,
    })
}

/// Puts a decal on the surface under the pointer, as one undo step, with the
/// settings of the selected decal if one is selected.
fn place(event: &ToolPointerEvent, ctx: &mut ToolModeContext, view: &View) -> bool {
    let (origin, direction) = view.ray(event.norm_x, event.norm_y);
    let hit = {
        let world = ctx.state.scene.world();
        let surfaces = Surfaces::collect(&world, &|entity| decal_of(&world, entity).is_some());
        surfaces.cast_with_normal(&world, origin, direction)
    };
    let Some((distance, normal)) = hit else {
        return false;
    };
    let component = selected(ctx.state).map_or_else(
        || {
            // It lies along the surface, so what stands steeply to it is another.
            let mut component = DecalComponent {
                max_angle: 80.0,
                ..Default::default()
            };
            decals_component::seed_new(&mut component);
            component
        },
        |picked| picked.component,
    );
    let result = execute_command(
        ctx.state,
        SceneCommand::AddObjectWithComponents {
            data: SceneObjectData {
                id: String::new(),
                name: "Decal".into(),
                object_type: ObjectType::Empty,
                transform: Transform {
                    position: (origin + direction * distance).to_array(),
                    rotation: surface_rotation(normal),
                    scale: [1.0; 3],
                },
                visible: true,
                locked: false,
                parent: None,
                children: vec![],
                scene_path: String::new(),
                props: Default::default(),
                component_instances: None,
            },
            parent_id: None,
            components: vec![TypedComponent::new(component)],
        },
    );
    if let Some(id) = result.affected_ids.first() {
        execute_command(
            ctx.state,
            SceneCommand::SelectObject {
                id: Some(id.clone()),
            },
        );
    }
    true
}

fn finish(state: &mut LevelEditorState) -> bool {
    let Some(sizing) = state.editor.plugins.get_mut::<DecalTool>().sizing.take() else {
        return false;
    };
    sizing
        .property
        .finish(state, rust_i18n::t!("Decals.Mode.Resize").to_string());
    true
}

fn cancel(state: &mut LevelEditorState) -> bool {
    let Some(sizing) = state.editor.plugins.get_mut::<DecalTool>().sizing.take() else {
        return false;
    };
    sizing.property.cancel(state);
    true
}

fn press(event: &ToolPointerEvent, ctx: &mut ToolModeContext) -> ToolPointerResult {
    // A release that never came.
    finish(ctx.state);
    let mods = event.holding_mods;
    if ctx.state.play.pie.active || mods.alt || mods.shift || mods.secondary() {
        return ToolPointerResult::PassThrough;
    }
    let Some(view) = View::of(ctx) else {
        return ToolPointerResult::PassThrough;
    };
    if let Some(picked) = selected(ctx.state) {
        let dots = picked.shape.dots(HANDLE_COLOR);
        if let Some(dot) = handles::pick(&view, &dots, event.norm_x, event.norm_y) {
            if let Some(axis) =
                AxisDrag::begin(&view, dot.position, dot.axis, event.norm_x, event.norm_y)
            {
                let size = picked.component.size;
                ctx.state.editor.plugins.get_mut::<DecalTool>().sizing = Some(Sizing {
                    property: PropertyDrag::new(
                        picked.target,
                        vec![("size", HandleValue::Triple(size))],
                    ),
                    axis,
                    face: dot.id,
                    size,
                    scale: picked.scale,
                });
            }
            return ToolPointerResult::Consumed;
        }
    }
    // The gizmo's handles stay the gizmo's.
    if SceneInteraction::handle_under_pointer() || !place(event, ctx, &view) {
        return ToolPointerResult::PassThrough;
    }
    ToolPointerResult::Consumed
}

/// The box stays centred: a face pulled out moves the opposite one out too.
fn resized(size: [f32; 3], scale: [f32; 3], axis: usize, travel: f64) -> [f32; 3] {
    let mut resized = size;
    resized[axis] = (size[axis] + 2.0 * travel as f32 / scale[axis].max(1e-4)).max(LEAST_SIZE);
    resized
}

fn follow(event: &ToolPointerEvent, ctx: &mut ToolModeContext) -> ToolPointerResult {
    let Some(mut sizing) = ctx
        .state
        .editor
        .plugins
        .get_or_default::<DecalTool>()
        .sizing
    else {
        return ToolPointerResult::PassThrough;
    };
    let travel =
        View::of(ctx).and_then(|view| sizing.axis.travel(&view, event.norm_x, event.norm_y));
    if let Some(travel) = travel {
        let size = resized(sizing.size, sizing.scale, sizing.face.axis, travel);
        sizing
            .property
            .show(ctx.state, vec![("size", HandleValue::Triple(size))]);
        ctx.state.editor.plugins.get_mut::<DecalTool>().sizing = Some(sizing);
    }
    ToolPointerResult::Consumed
}

#[derive(Clone, Copy, Default)]
struct DecalMode;

impl ToolMode for DecalMode {
    fn id(&self) -> ToolModeId {
        DECAL_MODE
    }

    fn label(&self) -> String {
        rust_i18n::t!("Decals.Mode.Name").to_string()
    }

    fn icon(&self) -> ui::IconName {
        ui::IconName::FrameSelect
    }

    fn description(&self) -> String {
        rust_i18n::t!("Decals.Mode.Description").to_string()
    }

    fn on_mode_entered(&mut self, _: &mut ToolModeContext) {}

    fn on_mode_exited(&mut self, ctx: &mut ToolModeContext) {
        cancel(ctx.state);
    }

    fn status(&self, _: &ToolModeContext) -> Option<StatusReadout> {
        Some(StatusReadout {
            text: rust_i18n::t!("Decals.Mode.Hint").to_string(),
            tooltip: None,
        })
    }

    // The box and arrow are drawn for any selected decal (`decals_component`'s
    // editor lines); the mode adds the handles.
    fn overlay(&self, state: &LevelEditorState) -> ToolOverlay {
        let mut overlay = ToolOverlay::default();
        if let Some(picked) = selected(state) {
            handles::draw(&mut overlay, &picked.shape.dots(HANDLE_COLOR));
        }
        overlay
    }

    fn on_pointer(
        &mut self,
        event: &ToolPointerEvent,
        ctx: &mut ToolModeContext,
    ) -> ToolPointerResult {
        let left = event.button == Some(MouseButton::Left);
        match event.kind {
            PointerKind::Down if left => press(event, ctx),
            PointerKind::Drag => follow(event, ctx),
            PointerKind::Up if left && finish(ctx.state) => ToolPointerResult::Consumed,
            _ => ToolPointerResult::PassThrough,
        }
    }

    fn on_command(&mut self, command: EditorCommand, ctx: &mut ToolModeContext) -> bool {
        command == EditorCommand::Cancel && cancel(ctx.state)
    }

    fn clone_box(&self) -> Box<dyn ToolMode> {
        Box::new(*self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dragged_face_sizes_the_box_about_its_middle() {
        assert_eq!(
            resized([1.0, 2.0, 3.0], [1.0, 2.0, 1.0], 1, 1.0),
            [1.0, 3.0, 3.0]
        );
        assert_eq!(resized([1.0; 3], [1.0; 3], 0, -5.0)[0], LEAST_SIZE);
    }
}
