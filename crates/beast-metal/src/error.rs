//! Error type for `beast-metal`. No `thiserror` dependency: this crate is
//! deliberately dependency-minimal (only `objc2-*` on macOS).

use std::fmt;

#[derive(Debug)]
pub enum MetalError {
    /// Metal backend was requested on a non-macOS target, or the device /
    /// library / PSO could not be created. `detail` is the human-readable
    /// cause (NSError description where available).
    Unavailable { detail: String },
    /// A shape / length / alignment contract was violated.
    BadShape {
        what: &'static str,
        got: usize,
        want: usize,
    },
    /// A buffer, arena, or dispatch was malformed.
    Invalid { detail: String },
    /// I/O failure (transport, file reads).
    Io(std::io::Error),
    /// A `MTLCommandBuffer` finished in an error state.
    CommandBuffer { detail: String },
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable { detail } => write!(f, "metal backend unavailable: {detail}"),
            Self::BadShape { what, got, want } => {
                write!(f, "{what}: got length {got}, want {want}")
            }
            Self::Invalid { detail } => write!(f, "invalid metal request: {detail}"),
            Self::Io(e) => write!(f, "io: {e}"),
            Self::CommandBuffer { detail } => write!(f, "command buffer failed: {detail}"),
        }
    }
}

impl std::error::Error for MetalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for MetalError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl MetalError {
    pub fn bad_shape(what: &'static str, got: usize, want: usize) -> Self {
        Self::BadShape { what, got, want }
    }
    pub fn invalid(detail: impl Into<String>) -> Self {
        Self::Invalid {
            detail: detail.into(),
        }
    }
    pub fn unavailable(detail: impl Into<String>) -> Self {
        Self::Unavailable {
            detail: detail.into(),
        }
    }
}
