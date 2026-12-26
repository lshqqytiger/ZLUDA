use crate::*;

pub(crate) struct Array {
    pub(crate) ptr: hipArray_t,
    pub(crate) zluda_flag: u32,
    pub(crate) mipmap_zero_height: bool,
    pub(crate) mipmap_zero_depth: bool,
}

impl Array {
    pub(crate) fn new(ptr: hipArray_t, zluda_flag: u32) -> Self {
        Self {
            ptr,
            zluda_flag,
            mipmap_zero_height: false,
            mipmap_zero_depth: false,
        }
    }
}

impl Wrap<hipArray> for Array {}

pub(crate) struct MipmappedArray {
    pub(crate) ptr: hipMipmappedArray_t,
    pub(crate) zluda_flag: u32,
    pub(crate) level_arrays: sync::Mutex<Vec<Option<Array>>>,
}

impl MipmappedArray {
    pub(crate) fn new(ptr: hipMipmappedArray_t, level: u32, zluda_flag: u32) -> Self {
        let mut level_arrays = Vec::with_capacity(level as usize);
        for _ in 0..level {
            level_arrays.push(None);
        }
        Self {
            ptr,
            zluda_flag,
            level_arrays: sync::Mutex::new(level_arrays),
        }
    }
}

impl Wrap<hipMipmappedArray> for MipmappedArray {}

#[inline]
pub unsafe fn hipArrayCreate(
    pHandle: *mut hipArray_t,
    pAllocateArray: *const HIP_ARRAY_DESCRIPTOR,
) -> hipError_t {
    if pHandle.is_null() || pAllocateArray.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let (zluda_flag, descriptor) = match HIP_RUNTIME.compatibility {
        Compatibility::Legacy {} => {
            let mut descriptor = unsafe { *pAllocateArray };
            let (zluda_flag, format) = legacy::array::get_non_broken_format(descriptor.Format);
            descriptor.Format = format;
            (zluda_flag, descriptor)
        }
        Compatibility::Modern { .. } => (0, unsafe { *pAllocateArray }),
    };
    let mut array = unsafe { mem::zeroed() };
    let hipArrayCreate = unwrap_fn!(HIP_RUNTIME.hipArrayCreate);
    hip_call!(hipArrayCreate(&mut array, &descriptor));
    let array = Array::new(array, zluda_flag);
    unsafe {
        let array = array.release();
        *pHandle = array.export();
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipArrayDestroy(array: hipArray_t) -> hipError_t {
    if array.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let array = unsafe { Array::import_mut(array) };
    let hipArrayDestroy = unwrap_fn!(HIP_RUNTIME.hipArrayDestroy);
    hip_call!(hipArrayDestroy(array.ptr));
    unsafe {
        array.drop();
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipArrayGetDescriptor(
    pArrayDescriptor: *mut HIP_ARRAY_DESCRIPTOR,
    array: hipArray_t,
) -> hipError_t {
    if pArrayDescriptor.is_null() || array.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let array = unsafe { Array::import_mut(array) };
    let mut descriptor = unsafe { mem::zeroed() };
    let hipArrayGetDescriptor = unwrap_fn!(HIP_RUNTIME.hipArrayGetDescriptor);
    hip_call!(hipArrayGetDescriptor(&mut descriptor, array.ptr));
    if let Compatibility::Legacy {} = HIP_RUNTIME.compatibility {
        descriptor.Format =
            legacy::array::get_broken_format_or_default(array.zluda_flag, descriptor.Format);
    }
    unsafe {
        *pArrayDescriptor = descriptor;
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipArray3DCreate(
    pHandle: *mut hipArray_t,
    pAllocateArray: *const HIP_ARRAY3D_DESCRIPTOR,
) -> hipError_t {
    if pHandle.is_null() || pAllocateArray.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let (zluda_flag, descriptor) = match HIP_RUNTIME.compatibility {
        Compatibility::Legacy {} => {
            let mut descriptor = unsafe { *pAllocateArray };
            let (zluda_flag, format) = legacy::array::get_non_broken_format(descriptor.Format);
            descriptor.Format = format;
            // For some reason HIP does not tolerate hipArraySurfaceLoadStore, even though
            // it works just fine
            descriptor.Flags &= !hipArraySurfaceLoadStore;
            (zluda_flag, descriptor)
        }
        Compatibility::Modern { .. } => (0, unsafe { *pAllocateArray }),
    };
    let mut array = unsafe { mem::zeroed() };
    let hipArray3DCreate = unwrap_fn!(HIP_RUNTIME.hipArray3DCreate);
    hip_call!(hipArray3DCreate(&mut array, &descriptor));
    let array = Array::new(array, zluda_flag);
    unsafe {
        let array = array.release();
        *pHandle = array.export();
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipArray3DGetDescriptor(
    pArrayDescriptor: *mut HIP_ARRAY3D_DESCRIPTOR,
    array: hipArray_t,
) -> hipError_t {
    if pArrayDescriptor.is_null() || array.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let array = unsafe { Array::import_mut(array) };
    let mut descriptor = unsafe { mem::zeroed() };
    let hipArray3DGetDescriptor = unwrap_fn!(HIP_RUNTIME.hipArray3DGetDescriptor);
    hip_call!(hipArray3DGetDescriptor(&mut descriptor, array.ptr));
    if array.mipmap_zero_height {
        descriptor.Height = 0;
    }
    if array.mipmap_zero_depth {
        descriptor.Depth = 0;
    }
    if let Compatibility::Legacy {} = HIP_RUNTIME.compatibility {
        descriptor.Format =
            legacy::array::get_broken_format_or_default(array.zluda_flag, descriptor.Format);
    }
    unsafe {
        *pArrayDescriptor = descriptor;
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipMipmappedArrayCreate(
    pHandle: *mut hipMipmappedArray_t,
    pMipmappedArrayDesc: *mut HIP_ARRAY3D_DESCRIPTOR,
    numMipmapLevels: u32,
) -> hipError_t {
    if pHandle.is_null() || pMipmappedArrayDesc.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let (zluda_flag, mut descriptor) = match HIP_RUNTIME.compatibility {
        Compatibility::Legacy {} => {
            let mut descriptor = unsafe { *pMipmappedArrayDesc };
            let (zluda_flag, format) = legacy::array::get_non_broken_format(descriptor.Format);
            descriptor.Format = format;
            (zluda_flag, descriptor)
        }
        Compatibility::Modern { .. } => (0, unsafe { *pMipmappedArrayDesc }),
    };
    let mut array = unsafe { mem::zeroed() };
    let hipMipmappedArrayCreate = unwrap_fn!(HIP_RUNTIME.hipMipmappedArrayCreate);
    hip_call!(hipMipmappedArrayCreate(
        &mut array,
        &mut descriptor,
        numMipmapLevels
    ));
    if (array as usize & 0b11) != 0 {
        let hipMipmappedArrayDestroy = unwrap_fn!(HIP_RUNTIME.hipMipmappedArrayDestroy);
        #[allow(unused_must_use)]
        unsafe {
            hipMipmappedArrayDestroy(array)
        };
        return hipError_t::hipErrorInvalidValue;
    }
    let array = MipmappedArray::new(array, numMipmapLevels, zluda_flag);
    unsafe {
        let array = array.release();
        *pHandle = array.export();
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipMipmappedArrayDestroy(hMipmappedArray: hipMipmappedArray_t) -> hipError_t {
    if hMipmappedArray.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let hMipmappedArray = unsafe { MipmappedArray::import_mut(hMipmappedArray) };
    let hipMipmappedArrayDestroy = unwrap_fn!(HIP_RUNTIME.hipMipmappedArrayDestroy);
    hip_call!(hipMipmappedArrayDestroy(hMipmappedArray.ptr));
    unsafe {
        hMipmappedArray.drop();
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipMipmappedArrayGetLevel(
    pLevelArray: *mut hipArray_t,
    hMipMappedArray: hipMipmappedArray_t,
    level: u32,
) -> hipError_t {
    if pLevelArray.is_null() || hMipMappedArray.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    fn hipMipmappedArrayGetLevel(
        pLevelArray: *mut hipArray_t,
        hMipMappedArray: hipMipmappedArray_t,
        level: u32,
    ) -> Result<(), hipError_t> {
        let array = unsafe { MipmappedArray::import_mut(hMipMappedArray) };
        let mut level_arrays = array.level_arrays.lock().unwrap();
        if (level as usize) >= level_arrays.len() {
            return Err(hipError_t::hipErrorInvalidValue);
        }
        let slot = &mut level_arrays[level as usize];
        if let Some(array) = slot {
            unsafe {
                *pLevelArray = array.export();
            }
        } else {
            let mut level_array = unsafe { mem::zeroed() };
            let hipMipmappedArrayGetLevel = unwrap_fn!(HIP_RUNTIME.hipMipmappedArrayGetLevel);
            hip_call!(hipMipmappedArrayGetLevel(
                &mut level_array,
                array.ptr,
                level
            ));
            let mut level_array = Array::new(level_array, array.zluda_flag);
            let array = unsafe { array.ptr.as_ref() }.unwrap();
            if array.height == 0 {
                level_array.mipmap_zero_height = true;
            }
            if array.depth == 0 {
                level_array.mipmap_zero_depth = true;
            }
            *slot = Some(level_array);
            let slot = slot.as_mut().unwrap();
            unsafe {
                *pLevelArray = slot.export();
            }
        }
        Ok(())
    }
    hipMipmappedArrayGetLevel(pLevelArray, hMipMappedArray, level).into()
}
