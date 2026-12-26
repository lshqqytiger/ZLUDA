use super::{hipfix, stream};
use crate::{
    hip_call_cuda,
    r#impl::hipfix::{array::TryIntoCuda, gl::IntoCuda},
};
use cuda_types::{CUarray, CUresult};
use hip_runtime_sys::*;
use std::{mem, slice};

pub(crate) unsafe fn sub_resource_get_mapped_array(
    array: *mut CUarray,
    resource: hipGraphicsResource_t,
    array_index: ::std::os::raw::c_uint,
    mip_level: ::std::os::raw::c_uint,
) -> Result<(), CUresult> {
    if array.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let resource = hipfix::gl::Resource::from_cuda(resource)?;
    let mapped_array = resource.get_mapped_array(array_index, mip_level)?;
    *array = mapped_array.try_into_cuda()?;
    Ok(())
}

pub(crate) unsafe fn register_buffer(
    resource: *mut hipGraphicsResource_t,
    buffer: u32,
    flags: ::std::os::raw::c_uint,
) -> Result<(), CUresult> {
    if resource.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    hipfix::gl::init_opengl();
    let mut hip_resource = mem::zeroed();
    hip_call_cuda!(hipGraphicsGLRegisterBuffer(
        &mut hip_resource,
        buffer,
        flags
    ));
    let hip_resource = Box::into_raw(Box::new(hipfix::gl::Resource::new(hip_resource)));
    *resource = hip_resource.into_cuda();
    Ok(())
}

pub(crate) unsafe fn register_image(
    resource: *mut hipGraphicsResource_t,
    image: u32,
    target: u32,
    flags: ::std::os::raw::c_uint,
) -> Result<(), CUresult> {
    if resource.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    hipfix::gl::init_opengl();
    let mut hip_resource = mem::zeroed();
    hip_call_cuda!(hipGraphicsGLRegisterImage(
        &mut hip_resource,
        image,
        target,
        flags
    ));
    let hip_resource = Box::into_raw(Box::new(hipfix::gl::Resource::new(hip_resource)));
    *resource = hip_resource.into_cuda();
    Ok(())
}

pub(crate) unsafe fn map_resources(
    count: ::std::os::raw::c_uint,
    resources: *mut hipGraphicsResource_t,
    stream: *mut stream::Stream,
) -> Result<(), CUresult> {
    if resources.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let stream = stream::as_hip_stream(stream)?;
    let mut resources = slice::from_raw_parts(resources, count as usize)
        .into_iter()
        .map(|&x| hipfix::gl::Resource::from_cuda(x).map(|x| x.to_hip()))
        .collect::<Result<Vec<_>, CUresult>>()?;
    hip_call_cuda! { hipGraphicsMapResources(count as i32, resources.as_mut_ptr(), stream) };
    Ok(())
}

pub(crate) unsafe fn resource_get_mapped_pointer_v2(
    p_dev_ptr: *mut hipDeviceptr_t,
    p_size: *mut usize,
    resource: hipGraphicsResource_t,
) -> Result<(), CUresult> {
    let resource = hipfix::gl::Resource::from_cuda(resource)?;
    hip_call_cuda!(hipGraphicsResourceGetMappedPointer(
        p_dev_ptr as _,
        p_size,
        resource.to_hip()
    ));
    Ok(())
}

pub(crate) unsafe fn unmap_resources(
    count: ::std::os::raw::c_uint,
    resources: *mut hipGraphicsResource_t,
    stream: *mut stream::Stream,
) -> Result<(), CUresult> {
    if resources.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let stream = stream::as_hip_stream(stream)?;
    let resources = slice::from_raw_parts(resources, count as usize)
        .into_iter()
        .map(|&x| hipfix::gl::Resource::from_cuda(x))
        .collect::<Result<Vec<_>, CUresult>>()?;
    let mut ptrs = resources.iter().map(|x| x.to_hip()).collect::<Vec<_>>();
    hip_call_cuda! { hipGraphicsUnmapResources(count as i32, ptrs.as_mut_ptr(), stream) };
    for resource in resources {
        resource.flush_mapped_arrays()?;
    }
    Ok(())
}

pub(crate) unsafe fn unregister_resource(resource: hipGraphicsResource_t) -> Result<(), CUresult> {
    let raw = hipfix::gl::Resource::raw_from_cuda(resource);
    if let Some(resource) = raw.as_ref() {
        hip_call_cuda!(hipGraphicsUnregisterResource(resource.to_hip()));
        drop(Box::from_raw(raw));
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_VALUE)
    }
}
