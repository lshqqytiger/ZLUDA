// This module is the central place for HIP workarounds
// TODO: investigate if workarounds are still necessary for newer HIP versions
// and move legacy-specific workarounds to hip_runtime crate
use super::{function::FunctionData, stream, LiveCheck};
use cuda_types::*;
use hip_runtime::*;
use std::{env, ptr};

pub(crate) mod array {
    use crate::{
        hip_call_cuda,
        r#impl::{memcpy3d_from_cuda, memory_type_from_cuda, FromCuda},
    };
    use cuda_types::*;
    use hip_runtime::*;
    use std::ptr;

    // memcpy3d fails when copying array1d arrays, so we mark all layered arrays by
    // settings LSB
    pub(crate) fn get(cuda: CUarray) -> hipArray_t {
        (cuda as usize & !3usize) as hipArray_t
    }

    pub(crate) fn to_cuda(array: hipArray_t, layered_dims: usize) -> CUarray {
        let a1d_layered = layered_dims as usize;
        ((array as usize) | a1d_layered) as CUarray
    }

    pub(crate) fn get_layered_dimensions(cuda: CUarray) -> usize {
        cuda as usize & 3usize
    }

    pub(crate) unsafe fn copy3d_async(
        stream: hipStream_t,
        copy_desc: &CUDA_MEMCPY3D,
    ) -> Result<(), CUresult> {
        let src = memcpy_get_array_dims(copy_desc.srcMemoryType, copy_desc.srcArray);
        let dst = memcpy_get_array_dims(copy_desc.dstMemoryType, copy_desc.dstArray);
        match (src, dst) {
            (Some(1), Some(2)) | (Some(2), Some(1)) => Err(CUresult::CUDA_ERROR_NOT_SUPPORTED),
            (Some(1), _) | (_, Some(1)) => {
                hip_call_cuda!(hipMemcpyParam2DAsync(
                    &memcpy3d_to_2d_layered(copy_desc)?,
                    stream
                ));
                Ok(())
            }
            _ => {
                // hipDrvMemcpy3D does not respect pitch parameter if src or target is an array
                let hip_copy_desc = memcpy3d_from_cuda(copy_desc)?;
                if (hip_copy_desc.srcMemoryType == hipMemoryType::hipMemoryTypeArray
                    || hip_copy_desc.dstMemoryType == hipMemoryType::hipMemoryTypeArray)
                    && (hip_copy_desc.dstPitch > hip_copy_desc.WidthInBytes
                        || hip_copy_desc.srcPitch > hip_copy_desc.WidthInBytes)
                {
                    if hip_copy_desc.srcPitch > hip_copy_desc.WidthInBytes
                        && (hip_copy_desc.srcMemoryType == hipMemoryType::hipMemoryTypeDevice
                            || hip_copy_desc.srcMemoryType == hipMemoryType::hipMemoryTypeHost)
                        && hip_copy_desc.dstMemoryType == hipMemoryType::hipMemoryTypeArray
                    {
                        if hip_copy_desc.srcXInBytes != 0
                            || hip_copy_desc.srcY != 0
                            || hip_copy_desc.srcZ != 0
                        {
                            return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
                        }
                        if hip_copy_desc.dstXInBytes != 0 || hip_copy_desc.dstY != 0 {
                            return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
                        }
                        let mut temporary_buffer = ptr::null_mut();
                        hip_call_cuda!(hipMalloc(
                            &mut temporary_buffer,
                            hip_copy_desc.WidthInBytes as usize
                                * hip_copy_desc.Height as usize
                                * hip_copy_desc.Depth as usize
                        ));
                        let mut reduce_pitch = hip_copy_desc.clone();
                        reduce_pitch.dstMemoryType = hipMemoryType::hipMemoryTypeDevice;
                        reduce_pitch.dstDevice = hipDeviceptr_t(temporary_buffer);
                        reduce_pitch.dstArray = ptr::null_mut();
                        reduce_pitch.dstZ = 0;
                        hip_call_cuda!(hipDrvMemcpy3DAsync(&reduce_pitch, stream));
                        let mut final_copy = hip_copy_desc.clone();
                        final_copy.srcMemoryType = hipMemoryType::hipMemoryTypeDevice;
                        final_copy.srcDevice = hipDeviceptr_t(temporary_buffer);
                        final_copy.srcPitch = final_copy.WidthInBytes;
                        hip_call_cuda!(hipDrvMemcpy3DAsync(&final_copy, stream));
                        Ok(())
                        /*
                        hip_call_cuda!(hipStreamAddCallback(
                            stream,
                            Some(free_device_allocation),
                            temporary_buffer,
                            0
                        ));
                         */
                    } else {
                        Err(CUresult::CUDA_ERROR_NOT_SUPPORTED)
                    }
                } else {
                    hip_call_cuda!(hipDrvMemcpy3DAsync(&hip_copy_desc, stream));
                    Ok(())
                }
            }
        }
    }

    pub(crate) unsafe fn copy3d(copy_desc: &CUDA_MEMCPY3D) -> Result<(), CUresult> {
        let src = memcpy_get_array_dims(copy_desc.srcMemoryType, copy_desc.srcArray);
        let dst = memcpy_get_array_dims(copy_desc.dstMemoryType, copy_desc.dstArray);
        match (src, dst) {
            (Some(1), Some(2)) | (Some(2), Some(1)) => Err(CUresult::CUDA_ERROR_NOT_SUPPORTED),
            (Some(1), _) | (_, Some(1)) => {
                hip_call_cuda!(hipMemcpyParam2D(&memcpy3d_to_2d_layered(copy_desc)?));
                Ok(())
            }
            _ => {
                // hipDrvMemcpy3D does not respect pitch parameter if src or target is an array
                let hip_copy_desc = memcpy3d_from_cuda(copy_desc)?;
                if (hip_copy_desc.srcMemoryType == hipMemoryType::hipMemoryTypeArray
                    || hip_copy_desc.dstMemoryType == hipMemoryType::hipMemoryTypeArray)
                    && (hip_copy_desc.dstPitch > hip_copy_desc.WidthInBytes
                        || hip_copy_desc.srcPitch > hip_copy_desc.WidthInBytes)
                {
                    if hip_copy_desc.srcPitch > hip_copy_desc.WidthInBytes
                        && (hip_copy_desc.srcMemoryType == hipMemoryType::hipMemoryTypeDevice
                            || hip_copy_desc.srcMemoryType == hipMemoryType::hipMemoryTypeHost)
                        && hip_copy_desc.dstMemoryType == hipMemoryType::hipMemoryTypeArray
                    {
                        if hip_copy_desc.srcXInBytes != 0
                            || hip_copy_desc.srcY != 0
                            || hip_copy_desc.srcZ != 0
                        {
                            return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
                        }
                        if hip_copy_desc.dstXInBytes != 0 || hip_copy_desc.dstY != 0 {
                            return Err(CUresult::CUDA_ERROR_NOT_SUPPORTED);
                        }
                        let mut temporary_buffer = ptr::null_mut();
                        hip_call_cuda!(hipMalloc(
                            &mut temporary_buffer,
                            hip_copy_desc.WidthInBytes as usize
                                * hip_copy_desc.Height as usize
                                * hip_copy_desc.Depth as usize
                        ));
                        let mut reduce_pitch = hip_copy_desc.clone();
                        reduce_pitch.dstMemoryType = hipMemoryType::hipMemoryTypeDevice;
                        reduce_pitch.dstDevice = hipDeviceptr_t(temporary_buffer);
                        reduce_pitch.dstArray = ptr::null_mut();
                        reduce_pitch.dstZ = 0;
                        hip_call_cuda!(hipDrvMemcpy3D(&reduce_pitch));
                        let mut final_copy = hip_copy_desc.clone();
                        final_copy.srcMemoryType = hipMemoryType::hipMemoryTypeDevice;
                        final_copy.srcDevice = hipDeviceptr_t(temporary_buffer);
                        final_copy.srcPitch = final_copy.WidthInBytes;
                        hip_call_cuda!(hipDrvMemcpy3D(&final_copy));
                        hip_call_cuda!(hipFree(temporary_buffer));
                        Ok(())
                    } else {
                        Err(CUresult::CUDA_ERROR_NOT_SUPPORTED)
                    }
                } else {
                    hip_call_cuda!(hipDrvMemcpy3D(&hip_copy_desc));
                    Ok(())
                }
            }
        }
    }

    unsafe fn memcpy3d_to_2d_layered(desc_3d: &CUDA_MEMCPY3D) -> Result<hip_Memcpy2D, CUresult> {
        Ok(hip_Memcpy2D {
            srcXInBytes: desc_3d.srcXInBytes,
            srcY: desc_3d.srcY,
            srcMemoryType: memory_type_from_cuda(desc_3d.srcMemoryType),
            srcHost: desc_3d.srcHost,
            srcDevice: FromCuda::from_cuda(desc_3d.srcDevice),
            srcArray: get(desc_3d.srcArray),
            srcPitch: desc_3d.srcPitch,
            dstXInBytes: desc_3d.dstXInBytes,
            dstY: desc_3d.dstY,
            dstMemoryType: memory_type_from_cuda(desc_3d.dstMemoryType),
            dstHost: desc_3d.dstHost,
            dstDevice: FromCuda::from_cuda(desc_3d.dstDevice),
            dstArray: get(desc_3d.dstArray),
            dstPitch: desc_3d.dstPitch,
            WidthInBytes: desc_3d.WidthInBytes,
            Height: desc_3d.Depth,
        })
    }

    fn memcpy_get_array_dims(type_: CUmemorytype, array: CUarray) -> Option<usize> {
        if type_ == CUmemorytype::CU_MEMORYTYPE_ARRAY {
            let dims = get_layered_dimensions(array);
            Some(dims)
        } else {
            None
        }
    }
}

// Somehow if we get a global with hipModuleGetGlobal and pass NULL as bytes,
// then this global is later unusable (e.g. copying to it returns
// CUDA_ERROR_INVALID_VALUE)
pub(crate) unsafe fn module_get_global(
    dptr: *mut hipDeviceptr_t,
    mut bytes: *mut usize,
    hip_module: *mut ihipModule_t,
    name: *const i8,
) -> hipError_t {
    let mut unused = 0usize;
    if bytes == ptr::null_mut() {
        bytes = &mut unused;
    }
    hipModuleGetGlobal(dptr, bytes, hip_module, name)
}

pub(crate) unsafe fn override_occupancy(
    function: &FunctionData,
    min_grid_size: *mut i32,
    block_size: *mut i32,
) {
    let block_size_override = if let Some((min_block_size, max_block_size)) = function.group_size {
        if (*block_size as u32) < min_block_size {
            Some(min_block_size as f64)
        } else if (*block_size as u32) > max_block_size {
            Some(max_block_size as f64)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(new_block_size) = block_size_override {
        let threads = (*min_grid_size as f64) * (*block_size as f64);
        let grid_size = (threads / new_block_size).round();
        *min_grid_size = grid_size as i32;
        *block_size = new_block_size as i32;
    }
}

pub(crate) fn validate_block_size(
    function: &FunctionData,
    block_dim_x: u32,
    block_dim_y: u32,
    block_dim_z: u32,
) -> Result<(), CUresult> {
    if let Some((min_size, max_size)) = function.group_size {
        let requested_size = block_dim_x * block_dim_y * block_dim_z;
        if requested_size < min_size || requested_size > max_size {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
    }
    Ok(())
}

// HACK ALERT
// GeekBench expects device memory allocations to be zeroed out
// We would prefer to zero-out every buffer on allocation, but
// there is no way to zero-out device memory synchronously.
// cuMemset*/hipMemset* are not synchronous:
// (https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html#api-sync-behavior__memset)
pub(crate) fn should_zero_buffers() -> Option<bool> {
    let path = env::current_exe().ok()?;
    let name = path.file_name()?;
    let s_name = name.to_str()?.to_ascii_lowercase();
    Some(s_name.contains("geekbench"))
}

// We round up all allocations to be multiple of 4.
// This helps with implementing cuMemsetD8_v2_ptds:
// right now in HIP there's no  _spt for single byte memset,
// there's only one four byte one
pub(crate) fn alloc_round_up(bytesize: usize) -> usize {
    ((bytesize + 3) / 4) * 4
}

//              ┌────────────┬─────────────┐
//              │   Normal   │ _ptds/_ptsz │
// ┌────────────┼────────────┼─────────────┤
// │       NULL │   legacy   │ per-thread  │
// ├────────────┼────────────┼─────────────┤
// │     legacy │   legacy   │   legacy    │
// ├────────────┼────────────┼─────────────┤
// │ per-thread │ per-thread │ per-thread  │
// └────────────┴────────────┴─────────────┘
// Unfortunately, explicit legacy stream does not exist in HIP
// We need to call non-ptds functions if the legacy stream has been explicitly requested
pub(crate) fn as_default_stream_per_thread(
    stream: *mut stream::Stream,
    default_stream_per_thread: bool,
) -> Option<hipStream_t> {
    match (stream, default_stream_per_thread) {
        (stream::CU_STREAM_NULL, false) => Some(hipStreamNull),
        (stream::CU_STREAM_NULL, true) => Some(hipStreamPerThread),
        (stream::CU_STREAM_LEGACY, _) => Some(hipStreamNull),
        (stream::CU_STREAM_PER_THREAD, _) => Some(hipStreamPerThread),
        _ => None,
    }
}

pub(crate) unsafe fn as_hip_stream_per_thread(
    stream: *mut stream::Stream,
    default_stream_per_thread: bool,
) -> Result<hipStream_t, CUresult> {
    Ok(
        match as_default_stream_per_thread(stream, default_stream_per_thread) {
            Some(s) => s,
            None => LiveCheck::as_result(stream)?.base,
        },
    )
}

// I don't know why, but hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
// sometimes returns 0, which is clearly wrong
pub(crate) unsafe fn occupancy_max_potential_blocks_per_multiprocessor(num_blocks: *mut i32) {
    *num_blocks = i32::max(*num_blocks, 1);
}
