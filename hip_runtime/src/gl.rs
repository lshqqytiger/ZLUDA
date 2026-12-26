use crate::*;
use itertools::Itertools;
use rustc_hash::FxHashMap;
use std::{collections::hash_map::Entry, mem, ptr, slice, sync};

// As of ROCm ~5.6, if you call some OpenGL interop functions (hipGraphicsGLRegisterBuffer and such) without
// calling OpenGL interop functions first, you get failures due to OpenGL interop being uninitialized.
// Calling hipGLGetDevices(...) internally calls setupGLInteropOnce which sets up required interop:
// https://github.com/ROCm-Developer-Tools/clr/blob/5a0085e5166640b1a93822454aa6652335740de4/hipamd/src/hip_gl.cpp#L92C36-L92C54
#[allow(unused_must_use)]
unsafe fn init_opengl() {
    unsafe {
        hipGLGetDevices(ptr::null_mut(), ptr::null_mut(), 0, hipGLDeviceList(0));
    }
}

struct Resource {
    ptr: hipGraphicsResource_t,
    mapped_arrays: sync::Mutex<FxHashMap<u32, Box<Array>>>,
}

impl Resource {
    fn new(ptr: hipGraphicsResource_t) -> Self {
        Self {
            ptr,
            mapped_arrays: sync::Mutex::new(FxHashMap::default()),
        }
    }
}

impl Wrap<hipGraphicsResource> for Resource {}

#[inline]
pub unsafe fn hipGraphicsGLRegisterBuffer(
    resource: *mut *mut hipGraphicsResource,
    buffer: GLuint,
    flags: u32,
) -> hipError_t {
    if resource.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    unsafe {
        init_opengl();
    }
    let mut res = unsafe { mem::zeroed() };
    let hipGraphicsGLRegisterBuffer = unwrap_fn!(HIP_RUNTIME.hipGraphicsGLRegisterBuffer);
    hip_call!(hipGraphicsGLRegisterBuffer(&mut res, buffer, flags));
    let res = Resource::new(res);
    unsafe {
        let res = res.release();
        *resource = res.export();
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipGraphicsGLRegisterImage(
    resource: *mut *mut hipGraphicsResource,
    image: GLuint,
    target: GLenum,
    flags: u32,
) -> hipError_t {
    if resource.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    unsafe {
        init_opengl();
    }
    let mut res = unsafe { mem::zeroed() };
    let hipGraphicsGLRegisterImage = unwrap_fn!(HIP_RUNTIME.hipGraphicsGLRegisterImage);
    hip_call!(hipGraphicsGLRegisterImage(&mut res, image, target, flags));
    let res = Resource::new(res);
    unsafe {
        let res = res.release();
        *resource = res.export();
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipGraphicsMapResources(
    count: i32,
    resources: *mut hipGraphicsResource_t,
    stream: hipStream_t,
) -> hipError_t {
    if resources.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    fn hipGraphicsMapResources(
        count: i32,
        resources: *mut hipGraphicsResource_t,
        stream: hipStream_t,
    ) -> Result<(), hipError_t> {
        let resources = unsafe { slice::from_raw_parts(resources, count as usize) };
        let mut resources = resources
            .into_iter()
            .map(|&x| {
                if x.is_null() {
                    return Err(hipError_t::hipErrorInvalidValue);
                }
                Ok(unsafe { Resource::import(x) }.ptr)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let hipGraphicsMapResources = unwrap_fn!(HIP_RUNTIME.hipGraphicsMapResources);
        hip_call!(hipGraphicsMapResources(
            count,
            resources.as_mut_ptr(),
            stream
        ));
        Ok(())
    }
    hipGraphicsMapResources(count, resources, stream).into()
}

#[inline]
pub unsafe fn hipGraphicsUnmapResources(
    count: i32,
    resources: *mut hipGraphicsResource_t,
    stream: hipStream_t,
) -> hipError_t {
    if resources.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    fn hipGraphicsUnmapResources(
        count: i32,
        resources: *mut hipGraphicsResource_t,
        stream: hipStream_t,
    ) -> Result<(), hipError_t> {
        let resources = unsafe { slice::from_raw_parts(resources, count as usize) };
        let resources = resources
            .into_iter()
            .map(|&x| {
                if x.is_null() {
                    return Err(hipError_t::hipErrorInvalidValue);
                }
                Ok(unsafe { Resource::import(x) })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut ptrs = resources.iter().map(|&x| x.ptr).collect::<Vec<_>>();
        let locks = resources
            .iter()
            .unique_by(|&&x| x.ptr)
            .map(|&x| x.mapped_arrays.lock().unwrap())
            .collect::<Vec<_>>();
        let hipGraphicsUnmapResources = unwrap_fn!(HIP_RUNTIME.hipGraphicsUnmapResources);
        hip_call!(hipGraphicsUnmapResources(count, ptrs.as_mut_ptr(), stream));
        for mut lock in locks {
            lock.clear();
        }
        Ok(())
    }
    hipGraphicsUnmapResources(count, resources, stream).into()
}

#[inline]
pub unsafe fn hipGraphicsResourceGetMappedPointer(
    devPtr: *mut *mut ffi::c_void,
    size: *mut usize,
    resource: hipGraphicsResource_t,
) -> hipError_t {
    if resource.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let resource = unsafe { Resource::import(resource) };
    let hipGraphicsResourceGetMappedPointer =
        unwrap_fn!(HIP_RUNTIME.hipGraphicsResourceGetMappedPointer);
    hip_call!(hipGraphicsResourceGetMappedPointer(
        devPtr,
        size,
        resource.ptr
    ));
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipGraphicsUnregisterResource(resource: hipGraphicsResource_t) -> hipError_t {
    if resource.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let resource = unsafe { Resource::import_mut(resource) };
    let hipGraphicsUnregisterResource = unwrap_fn!(HIP_RUNTIME.hipGraphicsUnregisterResource);
    hip_call!(hipGraphicsUnregisterResource(resource.ptr));
    unsafe {
        resource.drop();
    }
    hipError_t::hipSuccess
}

#[inline]
pub unsafe fn hipGraphicsSubResourceGetMappedArray(
    array: *mut hipArray_t,
    resource: hipGraphicsResource_t,
    arrayIndex: u32,
    mipLevel: u32,
) -> hipError_t {
    if array.is_null() || resource.is_null() || arrayIndex != 0 {
        return hipError_t::hipErrorInvalidValue;
    }
    let resource = unsafe { Resource::import(resource) };
    let mut mapped_arrays = resource.mapped_arrays.lock().unwrap();
    let mapped_array = match mapped_arrays.entry(mipLevel) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => {
            let mut array = unsafe { mem::zeroed() };
            let hipGraphicsSubResourceGetMappedArray =
                unwrap_fn!(HIP_RUNTIME.hipGraphicsSubResourceGetMappedArray);
            hip_call!(hipGraphicsSubResourceGetMappedArray(
                &mut array,
                resource.ptr,
                0,
                mipLevel
            ));
            entry.insert(Box::new(Array::new(array, 0)))
        }
    }
    .export();
    unsafe {
        *array = mapped_array;
    }
    hipError_t::hipSuccess
}
