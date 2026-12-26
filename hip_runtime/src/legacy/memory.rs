use crate::{legacy::IntoLegacy, *};

#[macro_export]
macro_rules! try_downcast {
    ($expr:expr, $type_from:ty => $type_to:ty) => {{
        {
            let value = $expr;
            if value <= (<$type_to>::MAX as $type_from) {
                value as $type_to
            } else {
                return Err(hipError_t::hipErrorNotSupported);
            }
        }
    }};
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct HIP_MEMCPY3D {
    srcXInBytes: ::std::os::raw::c_uint,
    srcY: ::std::os::raw::c_uint,
    srcZ: ::std::os::raw::c_uint,
    srcLOD: ::std::os::raw::c_uint,
    srcMemoryType: hipMemoryType,
    srcHost: *const ::std::os::raw::c_void,
    srcDevice: hipDeviceptr_t,
    srcArray: hipArray_t,
    srcPitch: ::std::os::raw::c_uint,
    srcHeight: ::std::os::raw::c_uint,
    dstXInBytes: ::std::os::raw::c_uint,
    dstY: ::std::os::raw::c_uint,
    dstZ: ::std::os::raw::c_uint,
    dstLOD: ::std::os::raw::c_uint,
    dstMemoryType: hipMemoryType,
    dstHost: *mut ::std::os::raw::c_void,
    dstDevice: hipDeviceptr_t,
    dstArray: hipArray_t,
    dstPitch: ::std::os::raw::c_uint,
    dstHeight: ::std::os::raw::c_uint,
    WidthInBytes: ::std::os::raw::c_uint,
    Height: ::std::os::raw::c_uint,
    Depth: ::std::os::raw::c_uint,
}

fn memory_type(memory_type: hipMemoryType) -> Option<hipMemoryType> {
    Some(hipMemoryType(match memory_type {
        hipMemoryType::hipMemoryTypeHost => 0,
        hipMemoryType::hipMemoryTypeDevice => 1,
        hipMemoryType::hipMemoryTypeArray => 2,
        hipMemoryType::hipMemoryTypeUnified => 3,
        hipMemoryType::hipMemoryTypeManaged => 4,
        _ => return None,
    }))
}

impl IntoLegacy<hip_Memcpy2D> for hip_Memcpy2D {
    #[inline]
    fn into_legacy(self) -> Result<hip_Memcpy2D, hipError_t> {
        Ok(hip_Memcpy2D {
            srcXInBytes: self.srcXInBytes,
            srcY: self.srcY,
            srcMemoryType: memory_type(self.srcMemoryType)
                .ok_or(hipError_t::hipErrorNotSupported)?,
            srcHost: self.srcHost,
            srcDevice: self.srcDevice,
            srcArray: self.srcArray,
            srcPitch: self.srcPitch,
            dstXInBytes: self.dstXInBytes,
            dstY: self.dstY,
            dstMemoryType: memory_type(self.dstMemoryType)
                .ok_or(hipError_t::hipErrorNotSupported)?,
            dstHost: self.dstHost,
            dstDevice: self.dstDevice,
            dstArray: self.dstArray,
            dstPitch: self.dstPitch,
            WidthInBytes: self.WidthInBytes,
            Height: self.Height,
        })
    }
}

impl IntoLegacy<HIP_MEMCPY3D> for crate::HIP_MEMCPY3D {
    #[inline]
    fn into_legacy(self) -> Result<HIP_MEMCPY3D, hipError_t> {
        let srcXInBytes = try_downcast!(self.srcXInBytes, usize => u32);
        let srcY = try_downcast!(self.srcY, usize => u32);
        let srcZ = try_downcast!(self.srcZ, usize => u32);
        let srcLOD = try_downcast!(self.srcLOD, usize => u32);
        let srcPitch = try_downcast!(self.srcPitch, usize => u32);
        let srcHeight = try_downcast!(self.srcHeight, usize => u32);
        let dstXInBytes = try_downcast!(self.dstXInBytes, usize => u32);
        let dstY = try_downcast!(self.dstY, usize => u32);
        let dstZ = try_downcast!(self.dstZ, usize => u32);
        let dstLOD = try_downcast!(self.dstLOD, usize => u32);
        let dstPitch = try_downcast!(self.dstPitch, usize => u32);
        let dstHeight = try_downcast!(self.dstHeight, usize => u32);
        let WidthInBytes = try_downcast!(self.WidthInBytes, usize => u32);
        let Height = try_downcast!(self.Height, usize => u32);
        let Depth = try_downcast!(self.Depth, usize => u32);
        Ok(HIP_MEMCPY3D {
            srcXInBytes,
            srcY,
            srcZ,
            srcLOD,
            srcMemoryType: memory_type(self.srcMemoryType)
                .ok_or(hipError_t::hipErrorNotSupported)?,
            srcHost: self.srcHost,
            srcDevice: self.srcDevice,
            srcArray: self.srcArray,
            srcPitch,
            srcHeight,
            dstXInBytes,
            dstY,
            dstZ,
            dstLOD,
            dstMemoryType: memory_type(self.dstMemoryType)
                .ok_or(hipError_t::hipErrorNotSupported)?,
            dstHost: self.dstHost,
            dstDevice: self.dstDevice,
            dstArray: self.dstArray,
            dstPitch,
            dstHeight,
            WidthInBytes,
            Height,
            Depth,
        })
    }
}
