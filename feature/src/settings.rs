//! The decals' host settings, described once (as `helio_settings` describes
//! the renderer's).

use helio_settings::{choice, pick, Group, Resolved};

use crate::DEFAULT_DECALS;

/// How many decals a scene draws. A host lists it with its other settings
/// groups, and sizes the decals' packed rows from [`decal_limit`]: the pass
/// follows the buffer it is given.
pub static DECAL_SETTINGS: Group = Group {
    key: "decals",
    title: "Decals",
    description: "Projected decals",
    settings: &[pick(
        "max_decals",
        "Decals per Scene",
        "Decals",
        &[
            choice("64", "64"),
            choice("256", "256"),
            choice("1024", "1,024"),
            choice("4096", "4,096"),
            choice("16384", "16,384"),
        ],
        "64",
        "The most decals drawn at once; further ones are left out. Each takes 128 bytes of \
         video memory, and a screen tile pays only for the decals that reach it",
    )],
};

/// The limit `settings` (of [`DECAL_SETTINGS`]) hold.
pub fn decal_limit(settings: &Resolved) -> u32 {
    debug_assert!(std::ptr::eq(settings.group(), &DECAL_SETTINGS));
    settings
        .text("max_decals")
        .parse()
        .unwrap_or(DEFAULT_DECALS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Kind, Value};

    #[test]
    fn every_choice_is_a_limit_the_shader_holds() {
        assert_eq!(decal_limit(&DECAL_SETTINGS.defaults()), DEFAULT_DECALS);
        let Kind::Choice(options) = DECAL_SETTINGS.settings[0].kind else {
            panic!("a choice");
        };
        for option in options {
            let settings = DECAL_SETTINGS.resolve(|_| Some(Value::Text(option.value.into())));
            let limit = decal_limit(&settings);
            assert_eq!(limit.to_string(), option.value);
            assert!(limit <= crate::MAX_DECAL_LIMIT);
        }
    }
}
