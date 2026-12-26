use crate::{hip_call_cuda, r#impl::hipfix};
use cuda_types::{CUarray, CUresult};
use hip_runtime_sys::*;
use std::mem;

pub(crate) unsafe fn set_array(
    surfref: *mut textureReference,
    array: CUarray,
    _flags: u32,
) -> Result<(), CUresult> {
    if array.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let array = hipfix::array::Array::from_cuda(array)?;
    let array = array.to_hip();
    let mut desc = mem::zeroed();
    hip_call_cuda!(hipArrayGetDescriptor(&mut desc, array));
    hip_call_cuda!(hipTexRefSetFormat(
        surfref,
        desc.Format,
        desc.NumChannels as i32,
    ));
    hip_call_cuda!(hipTexRefSetArray(surfref, array, HIP_TRSA_OVERRIDE_FORMAT));
    Ok(())
}
