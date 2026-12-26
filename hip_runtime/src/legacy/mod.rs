//! HIP SDK 5 specific workarounds
pub mod array;
pub mod memory;

use crate::hipError_t;

pub(crate) trait IntoLegacy<T> {
    fn into_legacy(self) -> Result<T, hipError_t>;
}
