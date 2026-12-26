use crate::{legacy::IntoLegacy, *};

impl hip_Memcpy2D {
    #[inline]
    fn to_hip(&mut self) -> Result<(), hipError_t> {
        if self.srcMemoryType == hipMemoryType::hipMemoryTypeArray {
            if self.srcArray.is_null() {
                return Err(hipError_t::hipErrorInvalidValue);
            }
            let array = unsafe { Array::import(self.srcArray) };
            self.srcArray = array.ptr;
        }
        if self.dstMemoryType == hipMemoryType::hipMemoryTypeArray {
            if self.dstArray.is_null() {
                return Err(hipError_t::hipErrorInvalidValue);
            }
            let array = unsafe { Array::import(self.dstArray) };
            self.dstArray = array.ptr;
        }
        Ok(())
    }
}

impl HIP_MEMCPY3D {
    #[inline]
    fn to_hip(&mut self) -> Result<(), hipError_t> {
        if self.srcMemoryType == hipMemoryType::hipMemoryTypeArray {
            if self.srcArray.is_null() {
                return Err(hipError_t::hipErrorInvalidValue);
            }
            let array = unsafe { Array::import(self.srcArray) };
            self.srcArray = array.ptr;
        }
        if self.dstMemoryType == hipMemoryType::hipMemoryTypeArray {
            if self.dstArray.is_null() {
                return Err(hipError_t::hipErrorInvalidValue);
            }
            let array = unsafe { Array::import(self.dstArray) };
            self.dstArray = array.ptr;
        }
        Ok(())
    }
}

#[inline]
pub unsafe fn hipDrvMemcpy2DUnaligned(pCopy: *const hip_Memcpy2D) -> hipError_t {
    if pCopy.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    fn hipDrvMemcpy2DUnaligned(pCopy: *const hip_Memcpy2D) -> Result<(), hipError_t> {
        let mut copy = unsafe { *pCopy };
        copy.to_hip()?;
        let hipDrvMemcpy2DUnaligned = unwrap_fn!(HIP_RUNTIME.hipDrvMemcpy2DUnaligned);
        let copy = if let Compatibility::Legacy {} = HIP_RUNTIME.compatibility {
            copy.into_legacy()?
        } else {
            copy
        };
        unsafe { hipDrvMemcpy2DUnaligned(&copy) }.into()
    }
    hipDrvMemcpy2DUnaligned(pCopy).into()
}

#[inline]
pub unsafe fn hipMemcpyParam2D(pCopy: *const hip_Memcpy2D) -> hipError_t {
    if pCopy.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    fn hipMemcpyParam2D(pCopy: *const hip_Memcpy2D) -> Result<(), hipError_t> {
        let mut copy = unsafe { *pCopy };
        copy.to_hip()?;
        let hipMemcpyParam2D = unwrap_fn!(HIP_RUNTIME.hipMemcpyParam2D);
        let copy = if let Compatibility::Legacy {} = HIP_RUNTIME.compatibility {
            copy.into_legacy()?
        } else {
            copy
        };
        unsafe { hipMemcpyParam2D(&copy) }.into()
    }
    hipMemcpyParam2D(pCopy).into()
}

#[inline]
pub unsafe fn hipMemcpyParam2DAsync(pCopy: *const hip_Memcpy2D, stream: hipStream_t) -> hipError_t {
    if pCopy.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    fn hipMemcpyParam2DAsync(
        pCopy: *const hip_Memcpy2D,
        stream: hipStream_t,
    ) -> Result<(), hipError_t> {
        let mut copy = unsafe { *pCopy };
        copy.to_hip()?;
        let hipMemcpyParam2DAsync = unwrap_fn!(HIP_RUNTIME.hipMemcpyParam2DAsync);
        let copy = if let Compatibility::Legacy {} = HIP_RUNTIME.compatibility {
            copy.into_legacy()?
        } else {
            copy
        };
        unsafe { hipMemcpyParam2DAsync(&copy, stream) }.into()
    }
    hipMemcpyParam2DAsync(pCopy, stream).into()
}

#[inline]
pub unsafe fn hipDrvMemcpy3D(pCopy: *const HIP_MEMCPY3D) -> hipError_t {
    if pCopy.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    fn hipDrvMemcpy3D(pCopy: *const HIP_MEMCPY3D) -> Result<(), hipError_t> {
        let mut copy = unsafe { *pCopy };
        copy.to_hip()?;
        let hipDrvMemcpy3D = unwrap_fn!(HIP_RUNTIME.hipDrvMemcpy3D);
        if let Compatibility::Legacy {} = HIP_RUNTIME.compatibility {
            let copy = copy.into_legacy()?;
            unsafe { hipDrvMemcpy3D(&copy as *const _ as *const _) }
        } else {
            unsafe { hipDrvMemcpy3D(&copy) }
        }
        .into()
    }
    hipDrvMemcpy3D(pCopy).into()
}

#[inline]
pub unsafe fn hipDrvMemcpy3DAsync(pCopy: *const HIP_MEMCPY3D, stream: hipStream_t) -> hipError_t {
    if pCopy.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    fn hipDrvMemcpy3DAsync(
        pCopy: *const HIP_MEMCPY3D,
        stream: hipStream_t,
    ) -> Result<(), hipError_t> {
        let mut copy = unsafe { *pCopy };
        copy.to_hip()?;
        let hipDrvMemcpy3DAsync = unwrap_fn!(HIP_RUNTIME.hipDrvMemcpy3DAsync);
        if let Compatibility::Legacy {} = HIP_RUNTIME.compatibility {
            let copy = copy.into_legacy()?;
            unsafe { hipDrvMemcpy3DAsync(&copy as *const _ as *const _, stream) }
        } else {
            unsafe { hipDrvMemcpy3DAsync(&copy, stream) }
        }
        .into()
    }
    hipDrvMemcpy3DAsync(pCopy, stream).into()
}
