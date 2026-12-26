#![allow(warnings)]
#[cfg(feature = "legacy")]
pub mod hip_runtime_api_v5;
#[cfg(not(feature = "legacy"))]
pub mod hip_runtime_api_v6;
pub mod hip_runtime_api_ext {
    use crate::hipStream_t;

    pub const hipStreamNull: hipStream_t = 0 as _;
    pub const hipStreamPerThread: hipStream_t = 2 as _;
    pub const HIP_TRSA_OVERRIDE_FORMAT: u32 = 1;
}
pub use hip_runtime_api_ext::*;
#[cfg(feature = "legacy")]
pub use hip_runtime_api_v5::*;
#[cfg(not(feature = "legacy"))]
pub use hip_runtime_api_v6::*;

#[macro_export]
#[cfg(feature = "legacy")]
macro_rules! hipGetDeviceProperties {
    ($prop:expr, $id:expr) => {
        hipGetDeviceProperties($prop, $id)
    };
}
#[macro_export]
#[cfg(not(feature = "legacy"))]
macro_rules! hipGetDeviceProperties {
    ($prop:expr, $id:expr) => {
        hipGetDevicePropertiesR0600($prop, $id)
    };
}
