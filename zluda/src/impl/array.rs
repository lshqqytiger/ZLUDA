use super::hipfix;
use crate::{hip_call_cuda, r#impl::hipfix::array::TryIntoCuda};
use cuda_types::*;
use hip_runtime_sys::*;
use std::mem;

pub(crate) unsafe fn create_3d(
    array: *mut CUarray,
    desc: *const HIP_ARRAY3D_DESCRIPTOR,
) -> Result<(), CUresult> {
    if array.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if let Some(desc) = desc.as_ref() {
        let mut desc = *desc;
        let (zluda_flag, format) = hipfix::array::get_non_broken_format(desc.Format);
        desc.Format = format;
        hipfix::array::array_3d_create(&mut desc);
        let mut hip_array = mem::zeroed();
        hip_call_cuda!(hipArray3DCreate(&mut hip_array, &mut desc as _));
        let layered_dimensions = if desc.Flags & hipArrayLayered != 0 {
            if desc.Height == 0 {
                1usize
            } else {
                2
            }
        } else {
            0
        };
        let hip_array = Box::into_raw(Box::new(hipfix::array::Array::new_3d(
            hip_array,
            zluda_flag,
            layered_dimensions,
        )));
        *array = hip_array.try_into_cuda()?;
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_VALUE)
    }
}

pub(crate) unsafe fn get_descriptor_3d(
    array_descriptor: *mut CUDA_ARRAY3D_DESCRIPTOR,
    array: CUarray,
) -> Result<(), CUresult> {
    let layered = hipfix::array::get_layered_dimensions(array);
    let mut flags = if layered > 0 { CUDA_ARRAY3D_LAYERED } else { 0 };
    // HIP surfaces are always ld/st capable you want it or not
    flags |= CUDA_ARRAY3D_SURFACE_LDST;
    let array = hipfix::array::Array::from_cuda(array)?;
    if let Some(array_descriptor) = array_descriptor.as_mut() {
        let mut desc = mem::zeroed();
        hip_call_cuda!(hipArray3DGetDescriptor(&mut desc, array.to_hip()));
        let real_format =
            hipfix::array::get_broken_format_or_default(array.zluda_flag, desc.Format);
        *array_descriptor = CUDA_ARRAY3D_DESCRIPTOR {
            Width: desc.Width,
            Height: if array.mipmap_zero_height {
                // HIP returns 1 here for no good reason
                0
            } else {
                desc.Height
            },
            Depth: if array.mipmap_zero_depth {
                // HIP returns 1 here for no good reason
                0
            } else {
                desc.Depth
            },
            NumChannels: desc.NumChannels,
            Format: mem::transmute(real_format), // compatible
            Flags: flags,
        };
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_VALUE)
    }
}

pub(crate) unsafe fn create(
    array: *mut CUarray,
    desc: *const HIP_ARRAY_DESCRIPTOR,
) -> Result<(), CUresult> {
    if array.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if let Some(desc) = desc.as_ref() {
        let mut desc = *desc;
        let (zluda_flag, format) = hipfix::array::get_non_broken_format(desc.Format);
        desc.Format = format;
        let mut hip_array = mem::zeroed();
        hip_call_cuda!(hipArrayCreate(&mut hip_array, &desc));
        let hip_array = Box::into_raw(Box::new(hipfix::array::Array::new(hip_array, zluda_flag)));
        *array = hip_array.try_into_cuda()?;
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_VALUE)
    }
}

pub(crate) unsafe fn destroy(array: CUarray) -> Result<(), CUresult> {
    let raw = hipfix::array::Array::raw_from_cuda(array);
    if let Some(array) = raw.as_ref() {
        hip_call_cuda!(hipArrayDestroy(array.to_hip()));
        drop(Box::from_raw(raw));
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_VALUE)
    }
}

pub(crate) unsafe fn mipmapped_create(
    mipmapped_array: *mut CUmipmappedArray,
    mipmapped_array_desc: *const HIP_ARRAY3D_DESCRIPTOR,
    num_mipmap_levels: u32,
) -> Result<(), CUresult> {
    if let Some(mipmapped_array_desc) = (mipmapped_array_desc).as_ref() {
        let mut mipmapped_array_desc = *mipmapped_array_desc;
        let (zluda_flag, format) =
            hipfix::array::get_non_broken_format(mipmapped_array_desc.Format);
        mipmapped_array_desc.Format = format;
        let mut hip_array = mem::zeroed();
        hip_call_cuda!(hipMipmappedArrayCreate(
            &mut hip_array,
            &mut mipmapped_array_desc,
            num_mipmap_levels
        ));
        if (hip_array as usize & 0b11) != 0 {
            hip_call_cuda!(hipMipmappedArrayDestroy(hip_array));
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        let hip_array = Box::into_raw(Box::new(hipfix::array::MipmappedArray::new(
            hip_array,
            num_mipmap_levels,
            zluda_flag,
        )));
        *mipmapped_array = hip_array.try_into_cuda()?;
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_VALUE)
    }
}

pub(crate) unsafe fn mipmapped_destroy(mipmapped_array: CUmipmappedArray) -> Result<(), CUresult> {
    let raw = hipfix::array::MipmappedArray::raw_from_cuda(mipmapped_array);
    if let Some(mipmapped_array) = raw.as_ref() {
        hip_call_cuda!(hipMipmappedArrayDestroy(mipmapped_array.to_hip()));
        drop(Box::from_raw(raw));
        Ok(())
    } else {
        Err(CUresult::CUDA_ERROR_INVALID_VALUE)
    }
}

pub(crate) unsafe fn mipmapped_get_level(
    level_array: *mut CUarray,
    mipmapped_array: CUmipmappedArray,
    level: u32,
) -> Result<(), CUresult> {
    let mipmapped_array = hipfix::array::MipmappedArray::from_cuda(mipmapped_array)?;
    let array = mipmapped_array.get_level(level)?;
    *level_array = array.try_into_cuda()?;
    Ok(())
}
