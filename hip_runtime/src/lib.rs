//! Wrap amdhip64 library to achieve two goals:
//! 1. Support dlls with different names on Windows (amdhip64_7.dll, amdhip64_6.dll, amdhip64.dll)
//! 2. Fix HIP SDK 5 functions to match their behavior in later versions
//! This crate does not provide CUDA compatible functionality
#![allow(non_snake_case, non_upper_case_globals, non_camel_case_types)]
mod legacy;

pub mod array;
pub use array::*;
pub mod gl;
pub use gl::*;
pub mod surfobj;
pub use surfobj::*;
pub mod texref;
pub use texref::*;
pub mod texobj;
pub use texobj::*;
pub mod memory;
pub use memory::*;
pub mod unwrapped;

use hip_proc_macro::{hip_function_declarations, hip_nonfunction_declarations, hip_runtime_api};
use std::{ffi, mem, sync};
use zluda_log::Logger;

#[macro_export]
macro_rules! unwrap_fn {
    ($fn_ident: expr) => {
        if cfg!(debug_assertions) {
            $fn_ident.unwrap_or_else(|| panic!("Failed to load function {}", stringify!($fn_ident)))
        } else {
            $fn_ident.unwrap()
        }
    };
}

#[macro_export]
macro_rules! hip_call {
    ($call: expr) => {{
        let result = unsafe { $call };
        if result != hipError_t::hipSuccess {
            return result.into();
        }
    }};
}

static LOGGER: sync::LazyLock<Logger> = sync::LazyLock::new(|| Logger::hip());
pub static HIP_RUNTIME: sync::LazyLock<HipRuntime> = sync::LazyLock::new(|| HipRuntime::new());

impl Into<hipError_t> for Result<(), hipError_t> {
    fn into(self) -> hipError_t {
        match self {
            Ok(_) => hipError_t::hipSuccess,
            Err(e) => e,
        }
    }
}

impl Into<Result<(), hipError_t>> for hipError_t {
    fn into(self) -> Result<(), hipError_t> {
        match self {
            hipError_t::hipSuccess => Ok(()),
            e => Err(e),
        }
    }
}

pub(crate) trait Wrap<T>
where
    Self: Sized,
{
    /// give up ownership and return a mutable reference to self
    unsafe fn release<'a>(self) -> &'a mut Self {
        unsafe { Box::into_raw(Box::new(self)).as_mut_unchecked() }
    }
    /// from zluda
    unsafe fn import<'a>(ptr: *const T) -> &'a Self {
        unsafe { (ptr as *const Self).as_ref_unchecked() }
    }
    /// from zluda
    unsafe fn import_mut<'a>(ptr: *mut T) -> &'a mut Self {
        unsafe { (ptr as *mut Self).as_mut_unchecked() }
    }
}

trait WrapMut<T> {
    /// to zluda
    fn export(self) -> *mut T;
    /// regain ownership and drop
    unsafe fn drop(self);
}

impl<T, U: Wrap<T>> WrapMut<T> for &mut U {
    fn export(self) -> *mut T {
        self as *mut U as _
    }
    unsafe fn drop(self) {
        drop(unsafe { Box::from_raw(self) });
    }
}

#[cfg(windows)]
fn discover_hip_path() -> Option<String> {
    use std::{env, process};

    if let Ok(output) = process::Command::new("rocm-sdk")
        .arg("path")
        .arg("--root")
        .output()
    {
        let output = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !output.is_empty() {
            return Some(output);
        }
    }
    if let Ok(hip_path) = env::var("HIP_PATH") {
        return Some(hip_path);
    }
    if let Ok(hip_path) = env::var("HIP_PATH_72")
        .or_else(|_| env::var("HIP_PATH_71"))
        .or_else(|_| env::var("HIP_PATH_64"))
        .or_else(|_| env::var("HIP_PATH_62"))
        .or_else(|_| env::var("HIP_PATH_61"))
        .or_else(|_| env::var("HIP_PATH_57"))
        .or_else(|_| env::var("HIP_PATH_55"))
    {
        return Some(hip_path);
    }
    None
}

#[cfg(windows)]
fn load_library() -> libloading::Library {
    use libloading::os::windows::Library;
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use winapi::um::libloaderapi::GetModuleFileNameW;

    let lib = discover_hip_path()
        .and_then(|hip_path| unsafe {
            Library::new(format!("{}/bin/amdhip64_7.dll", hip_path))
                .or_else(|_| Library::new(format!("{}/bin/amdhip64_6.dll", hip_path)))
                .or_else(|_| Library::new(format!("{}/bin/amdhip64.dll", hip_path)))
                .ok()
        })
        .or_else(|| unsafe {
            Library::new("amdhip64_7.dll")
                .or_else(|_| Library::new("amdhip64_6.dll"))
                .or_else(|_| Library::new("amdhip64.dll"))
                .ok()
        })
        .expect("Failed to load amdhip64_7.dll, amdhip64_6.dll, or amdhip64.dll");
    let handle = lib.into_raw();
    let mut filename = [0u16; 260];
    let len = filename.len() as u32;
    let len = unsafe { GetModuleFileNameW(handle as _, filename.as_mut_ptr() as _, len) };
    if len != 0 {
        zluda_log::info!(
            LOGGER,
            "HIP Runtime: {}",
            OsString::from_wide(&filename).to_string_lossy()
        );
    }
    libloading::Library::from(unsafe { Library::from_raw(handle) })
}

#[cfg(not(windows))]
fn load_library() -> Library {
    todo!()
}

enum Compatibility {
    // v5
    Legacy {},
    // v6, v7
    Modern {
        hipGetDevicePropertiesR0600: Option<
            unsafe extern "C" fn(
                prop: *mut hipDeviceProp_tR0600,
                deviceId: ::std::os::raw::c_int,
            ) -> hipError_t,
        >,
    },
}

impl Compatibility {
    fn new(
        lib: &libloading::Library,
        hipRuntimeGetVersion: Option<
            unsafe extern "C" fn(runtimeVersion: *mut ::std::os::raw::c_int) -> hipError_t,
        >,
    ) -> Self {
        if let Some(hipRuntimeGetVersion) = hipRuntimeGetVersion {
            let mut runtime_version = 0;
            let result = unsafe { hipRuntimeGetVersion(&mut runtime_version) };
            if result == hipError_t::hipSuccess {
                return if runtime_version < 60000000 {
                    Self::new_legacy(lib)
                } else {
                    Self::new_modern(lib)
                };
            }
        }
        zluda_log::warn!(
            LOGGER,
            "Failed to get HIP runtime version, assuming the latest"
        );
        Self::new_modern(lib)
    }

    fn new_legacy(_lib: &libloading::Library) -> Self {
        Self::Legacy {}
    }

    fn new_modern(lib: &libloading::Library) -> Self {
        let hipGetDevicePropertiesR0600 = unsafe {
            lib.get::<unsafe extern "C" fn(
                *mut hipDeviceProp_tR0600,
                ::std::os::raw::c_int,
            ) -> hipError_t>(b"hipGetDevicePropertiesR0600").map(|x| *x).ok()
        };
        Self::Modern {
            hipGetDevicePropertiesR0600,
        }
    }
}

pub const hipStreamNull: hipStream_t = 0 as _;
pub const hipStreamPerThread: hipStream_t = 2 as _;
pub const HIP_TRSA_OVERRIDE_FORMAT: u32 = 1;

hip_nonfunction_declarations!();

#[inline]
pub fn hipGetDeviceProperties(
    prop: *mut hipDeviceProp_tR0600,
    device_id: ffi::c_int,
) -> hipError_t {
    match HIP_RUNTIME.compatibility {
        Compatibility::Legacy {} => {
            todo!()
        }
        Compatibility::Modern {
            hipGetDevicePropertiesR0600,
        } => {
            let hipGetDevicePropertiesR0600 = unwrap_fn!(hipGetDevicePropertiesR0600);
            unsafe { hipGetDevicePropertiesR0600(prop, device_id) }
        }
    }
}

hip_function_declarations!([
    // HIP SDK 5 arrays need format substitutions
    // Array-related functions without compatibility wrappers are not exported
    hipArrayCreate,
    hipArrayDestroy,
    hipArrayGetDescriptor,
    hipArray3DCreate,
    hipArray3DGetDescriptor,
    hipMipmappedArrayCreate,
    hipMipmappedArrayDestroy,
    hipMipmappedArrayGetLevel,
    hipCreateSurfaceObject,
    hipGetTextureObjectResourceDesc,
    hipTexObjectCreate,
    hipTexRefSetArray,
    hipGraphicsGLRegisterBuffer,
    hipGraphicsGLRegisterImage,
    hipGraphicsMapResources,
    hipGraphicsUnmapResources,
    hipGraphicsResourceGetMappedPointer,
    hipGraphicsUnregisterResource,
    hipGraphicsSubResourceGetMappedArray,
    hipExternalMemoryGetMappedMipmappedArray,
    hipMallocArray,
    hipMalloc3DArray,
    hipFreeArray,
    hipArrayGetInfo,
    hipMallocMipmappedArray,
    hipFreeMipmappedArray,
    hipGetMipmappedArrayLevel,
    hipMipmappedArrayGetMemoryRequirements,
    hipMemcpyAtoD,
    hipMemcpyDtoA,
    hipMemcpyAtoA,
    hipMemcpyAtoH,
    hipMemcpyAtoHAsync,
    hipMemcpyHtoA,
    hipMemcpyHtoAAsync,
    hipMemcpyToArray,
    hipMemcpyFromArray,
    hipMemcpy2DToArray,
    hipMemcpy2DToArrayAsync,
    hipMemcpy2DFromArray,
    hipMemcpy2DFromArrayAsync,
    hipMemcpy2DArrayToArray,
    hipMemcpyParam2D,
    hipMemcpyParam2DAsync,
    hipMemcpy3D,
    hipMemcpy3DAsync,
    hipMemcpy3DBatchAsync,
    hipMemcpy3DPeer,
    hipMemcpy3DPeerAsync,
    hipMemcpyFromArray_spt,
    hipMemcpy2DToArray_spt,
    hipMemcpy2DToArrayAsync_spt,
    hipMemcpy2DFromArray_spt,
    hipMemcpy2DFromArrayAsync_spt,
    hipMemcpy3D_spt,
    hipMemcpy3DAsync_spt,
    hipCreateTextureObject,
    hipGetChannelDesc,
    hipTexObjectGetResourceDesc,
    hipBindTextureToArray,
    hipBindTextureToMipmappedArray,
    hipTexRefGetArray,
    hipTexRefGetMipMappedArray,
    hipTexRefSetMipmappedArray,
    hipMemMapArrayAsync,
    hipGraphAddNode,
    hipGraphNodeSetParams,
    hipGraphExecNodeSetParams,
    hipDrvMemcpy2DUnaligned,
    hipDrvMemcpy3D,
    hipDrvMemcpy3DAsync,
    hipDrvGraphAddMemcpyNode,
    hipGraphAddMemcpyNode,
    hipGraphMemcpyNodeGetParams,
    hipGraphMemcpyNodeSetParams,
    hipGraphExecMemcpyNodeSetParams,
    hipDrvGraphMemcpyNodeGetParams,
    hipDrvGraphMemcpyNodeSetParams,
    hipDrvGraphExecMemcpyNodeSetParams,
    // HIP SDK 6 has breaking changes on device properties API
    hipGetDevicePropertiesR0600
]);

hip_runtime_api!([hipGetDevicePropertiesR0600]);

impl HipRuntime {
    #[inline]
    pub fn is_legacy(&self) -> bool {
        matches!(self.compatibility, Compatibility::Legacy {})
    }
}

unsafe impl Send for HipRuntime {}
unsafe impl Sync for HipRuntime {}
