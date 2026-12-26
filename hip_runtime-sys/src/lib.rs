#![allow(non_snake_case, non_upper_case_globals, non_camel_case_types)]
use hip_proc_macro::{hip_function_declarations, hip_nonfunction_declarations, hip_runtime_api};
use std::{ffi, sync};
use zluda_log::Logger;

static LOGGER: sync::LazyLock<Logger> = sync::LazyLock::new(|| Logger::hip());
pub static HIP_RUNTIME: sync::LazyLock<HipRuntime> = sync::LazyLock::new(|| HipRuntime::new());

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
        } => unsafe { hipGetDevicePropertiesR0600.unwrap()(prop, device_id) },
    }
}

hip_function_declarations!([hipGetDevicePropertiesR0600]);

hip_runtime_api!([hipGetDevicePropertiesR0600]);

impl HipRuntime {
    #[inline]
    pub fn is_legacy(&self) -> bool {
        matches!(self.compatibility, Compatibility::Legacy {})
    }
}

unsafe impl Send for HipRuntime {}
unsafe impl Sync for HipRuntime {}
