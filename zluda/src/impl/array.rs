use super::hipfix;
use cuda_types::*;
use hip_runtime::*;
use std::mem;

pub(crate) unsafe fn create_3d(
    array: *mut CUarray,
    allocate_array: *const HIP_ARRAY3D_DESCRIPTOR,
) -> hipError_t {
    if array.is_null() || allocate_array.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let mut hip_array = mem::zeroed();
    hip_call!(hipArray3DCreate(&mut hip_array, allocate_array));
    let desc = &*allocate_array;
    let layered_dimensions = if desc.Flags & hipArrayLayered != 0 {
        if desc.Height == 0 {
            1usize
        } else {
            2
        }
    } else {
        0
    };
    *array = hipfix::array::to_cuda(hip_array, layered_dimensions);
    hipError_t::hipSuccess
}

pub(crate) unsafe fn get_descriptor_3d(
    array_descriptor: *mut HIP_ARRAY3D_DESCRIPTOR,
    array: CUarray,
) -> hipError_t {
    if array_descriptor.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let desc = &mut *array_descriptor;
    let layered = hipfix::array::get_layered_dimensions(array);
    let array = hipfix::array::get(array);
    hip_call!(hipArray3DGetDescriptor(desc, array));
    desc.Flags = if layered > 0 { hipArrayLayered } else { 0 };
    // HIP surfaces are always ld/st capable you want it or not
    desc.Flags |= hipArraySurfaceLoadStore;
    hipError_t::hipSuccess
}
