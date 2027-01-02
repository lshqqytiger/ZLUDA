use super::{context, LiveCheck, ZludaObject};
use crate::{hip_call_cuda, r#impl::hipfix};
use cuda_types::{CUdeviceptr, CUhostFn, CUmemorytype, CUresult};
use hip_runtime_sys::*;
use std::{
    collections::BTreeSet,
    ffi::c_void,
    ptr,
    sync::{Mutex, MutexGuard},
};

pub(crate) const CU_STREAM_NULL: *mut Stream = 0 as *mut _;
pub(crate) const CU_STREAM_LEGACY: *mut Stream = 1 as *mut _;
pub(crate) const CU_STREAM_PER_THREAD: *mut Stream = 2 as *mut _;

pub(crate) type Stream = LiveCheck<StreamData>;

impl ZludaObject for StreamData {
    #[cfg(target_pointer_width = "64")]
    const LIVENESS_COOKIE: usize = 0x512097354de18d35;
    #[cfg(target_pointer_width = "32")]
    const LIVENESS_COOKIE: usize = 0x77d5cc0b;
    const LIVENESS_FAIL: CUresult = CUresult::CUDA_ERROR_INVALID_HANDLE;

    fn drop_with_result(&mut self, by_owner: bool) -> Result<(), CUresult> {
        if !by_owner {
            let ctx = unsafe { LiveCheck::as_result(self.ctx)? };
            {
                ctx.with_inner_mut(|ctx_mutable| {
                    ctx_mutable
                        .streams
                        .remove(&unsafe { LiveCheck::from_raw(&mut *self) });
                })?;
            }
        }
        hip_call_cuda!(hipStreamDestroy(self.base));
        streams_with_event()?.remove(&(self.base as usize));
        Ok(())
    }
}

pub(crate) struct StreamData {
    pub(crate) base: hipStream_t,
    pub(crate) ctx: *mut context::Context,
}

/// Streams that recorded an event since the last copy that had to wait for them
static STREAMS_WITH_EVENT: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

fn streams_with_event() -> Result<MutexGuard<'static, BTreeSet<usize>>, CUresult> {
    STREAMS_WITH_EVENT
        .lock()
        .map_err(|_| CUresult::CUDA_ERROR_UNKNOWN)
}

/// Every event goes through this function: see `prepare_copy`
pub(crate) unsafe fn record_event(event: hipEvent_t, stream: hipStream_t) -> Result<(), CUresult> {
    hip_call_cuda!(hipEventRecord(event, stream));
    streams_with_event()?.insert(stream as usize);
    Ok(())
}

/// HIP 5.7 on Windows has a bug. When a stream received a kernel, then an event, a copy between the
/// card and ordinary memory of the computer may not wait for the kernel: the program reads what the
/// memory contained before, without any error. This includes `cuMemcpyDtoH`. The copies are right
/// without an event, and with memory that HIP knows (`cuMemAllocHost`).
///
/// Call this before such a copy, with the two addresses. CUDA also waits for the stream when it
/// reads to ordinary memory: https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html
///
/// Found with streamOrderedAllocation of the cuda-samples, and seen with PyTorch. Measured on gfx803.
pub(crate) unsafe fn prepare_copy(
    addresses: [*const c_void; 2],
    stream: hipStream_t,
) -> Result<(), CUresult> {
    if !streams_with_event()?.contains(&(stream as usize)) {
        return Ok(());
    }
    if addresses.iter().all(|address| is_known(*address)) {
        return Ok(());
    }
    // The copy becomes a node of the graph: there is nothing to wait for
    let mut status = hipStreamCaptureStatus::hipStreamCaptureStatusNone;
    if hipStreamIsCapturing(stream, &mut status) == hipError_t::hipSuccess
        && status != hipStreamCaptureStatus::hipStreamCaptureStatusNone
    {
        return Ok(());
    }
    // Before waiting: another thread may record an event in the meantime
    streams_with_event()?.remove(&(stream as usize));
    hip_call_cuda!(hipStreamSynchronize(stream));
    Ok(())
}

/// Memory of the card, or memory of the computer that HIP allocated or registered. A null address
/// stands for a side that has no address, such as an array.
unsafe fn is_known(address: *const c_void) -> bool {
    if address.is_null() {
        return true;
    }
    let mut base = hipDeviceptr_t(ptr::null_mut());
    let mut size = 0;
    hipMemGetAddressRange(&mut base, &mut size, hipDeviceptr_t(address as _))
        == hipError_t::hipSuccess
}

/// `prepare_copy` for one side of a copy in 2D or 3D
pub(crate) fn address_of_side(
    memory_type: CUmemorytype,
    host: *const c_void,
    device: CUdeviceptr,
) -> *const c_void {
    match memory_type {
        CUmemorytype::CU_MEMORYTYPE_HOST => host,
        CUmemorytype::CU_MEMORYTYPE_UNIFIED => device.0 as _,
        _ => ptr::null(),
    }
}

pub(crate) unsafe fn create_with_priority(
    p_stream: *mut *mut Stream,
    flags: ::std::os::raw::c_uint,
    priority: ::std::os::raw::c_int,
) -> Result<(), CUresult> {
    if p_stream == ptr::null_mut() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let mut hip_stream = ptr::null_mut();
    hip_call_cuda!(hipStreamCreateWithPriority(
        &mut hip_stream,
        flags,
        priority
    ));
    let stream = Box::into_raw(Box::new(LiveCheck::new(StreamData {
        base: hip_stream,
        ctx: ptr::null_mut(),
    })));
    let ctx = context::with_current(|ctx| {
        ctx.with_inner_mut(|ctx_mutable| {
            ctx_mutable.streams.insert(stream);
        })?;
        Ok(LiveCheck::from_raw(ctx as *const _ as _))
    })??;
    (*stream).as_mut_unchecked().ctx = ctx;
    *p_stream = stream;
    Ok(())
}

pub(crate) unsafe fn begin_capture(
    stream: *mut Stream,
    mode: hipStreamCaptureMode,
) -> Result<(), CUresult> {
    let hip_stream = as_hip_stream(stream)?;
    hip_call_cuda! { hipStreamBeginCapture(hip_stream, mode) };
    Ok(())
}

pub(crate) unsafe fn end_capture(
    stream: *mut Stream,
    p_graph: *mut hipGraph_t,
) -> Result<(), CUresult> {
    let hip_stream = as_hip_stream(stream)?;
    hip_call_cuda! { hipStreamEndCapture(hip_stream, p_graph) };
    Ok(())
}

pub(crate) unsafe fn get_ctx(
    stream: *mut Stream,
    pctx: *mut *mut context::Context,
) -> Result<(), CUresult> {
    let ctx = if as_default_stream(stream).is_some() {
        context::with_current(|ctx| LiveCheck::from_raw(ctx as *const _ as _))?
    } else {
        let stream = LiveCheck::as_result(stream)?;
        stream.ctx
    };
    *pctx = ctx;
    Ok(())
}

pub(crate) unsafe fn synchronize(
    stream: *mut Stream,
    default_stream_per_thread: bool,
) -> Result<(), CUresult> {
    let hip_stream = hipfix::as_hip_stream_per_thread(stream, default_stream_per_thread)?;
    hip_call_cuda!(hipStreamSynchronize(hip_stream));
    Ok(())
}

pub(crate) unsafe fn thread_exchange_capture_mode(
    mode: *mut hipStreamCaptureMode,
) -> Result<(), CUresult> {
    hip_call_cuda!(hipThreadExchangeStreamCaptureMode(mode));
    Ok(())
}

pub(crate) unsafe fn destroy(stream: *mut Stream) -> Result<(), CUresult> {
    if as_default_stream(stream).is_some() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    LiveCheck::drop_box_with_result(stream, false)
}

pub(crate) fn as_default_stream(stream: *mut Stream) -> Option<hipStream_t> {
    match stream {
        CU_STREAM_NULL | CU_STREAM_LEGACY => Some(hipStreamNull),
        CU_STREAM_PER_THREAD => Some(hipStreamPerThread),
        _ => None,
    }
}

pub(crate) unsafe fn as_hip_stream(stream: *mut Stream) -> Result<hipStream_t, CUresult> {
    Ok(match as_default_stream(stream) {
        Some(s) => s,
        None => LiveCheck::as_result(stream)?.base,
    })
}

pub(crate) unsafe fn launch_host_func(
    stream: *mut Stream,
    fn_: CUhostFn,
    user_data: *mut ::std::os::raw::c_void,
) -> Result<(), CUresult> {
    let fn_ = *fn_.as_ref().ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    let hip_stream = as_hip_stream(stream)?;
    // TODO: use hipLaunchHostFunc when it comes to Windows
    //hip_call_cuda!(hipLaunchHostFunc(hip_stream, fn_, user_data));
    let callback = Box::new(HostCallback { fn_, user_data });
    hip_call_cuda!(hipStreamAddCallback(
        hip_stream,
        Some(steam_callback_to_host_func),
        Box::into_raw(callback) as _,
        0
    ));
    Ok(())
}

pub(crate) unsafe fn wait_event(
    stream: *mut Stream,
    h_event: hipEvent_t,
    flags: ::std::os::raw::c_uint,
    default_stream_per_thread: bool,
) -> Result<(), CUresult> {
    let hip_stream = hipfix::as_hip_stream_per_thread(stream, default_stream_per_thread)?;
    hip_call_cuda! { hipStreamWaitEvent(hip_stream, h_event, flags) };
    Ok(())
}

unsafe extern "C" fn steam_callback_to_host_func(
    _stream: hipStream_t,
    result: hipError_t,
    callback_ptr: *mut c_void,
) {
    if result != hipError_t::hipSuccess {
        return;
    }
    let callback_ptr = &*(callback_ptr as *const HostCallback);
    (callback_ptr.fn_)(callback_ptr.user_data);
}

struct HostCallback {
    #[allow(non_snake_case)]
    fn_: unsafe extern "system" fn(userData: *mut ::std::os::raw::c_void),
    user_data: *mut ::std::os::raw::c_void,
}

pub(crate) unsafe fn query(stream: *mut Stream) -> Result<(), CUresult> {
    let hip_stream = as_hip_stream(stream)?;
    hip_call_cuda! { hipStreamQuery(hip_stream) };
    Ok(())
}

pub(crate) unsafe fn get_capture_info(
    stream: *mut Stream,
    capture_status_out: *mut hipStreamCaptureStatus,
    id_out: *mut u64,
) -> Result<(), CUresult> {
    let hip_stream = as_hip_stream(stream)?;
    hip_call_cuda! { hipStreamGetCaptureInfo(hip_stream, capture_status_out, id_out) };
    Ok(())
}

pub(crate) unsafe fn get_capture_info_v2(
    stream: *mut Stream,
    capture_status_out: *mut hipStreamCaptureStatus,
    id_out: *mut u64,
    graph_out: *mut hipGraph_t,
    dependencies_out: *mut *const hipGraphNode_t,
    num_dependencies_out: *mut usize,
) -> Result<(), CUresult> {
    let hip_stream = as_hip_stream(stream)?;
    hip_call_cuda! { hipStreamGetCaptureInfo_v2(hip_stream, capture_status_out, id_out, graph_out, dependencies_out, num_dependencies_out) };
    Ok(())
}

pub(crate) unsafe fn get_flags(stream: *mut Stream, flags: *mut u32) -> Result<(), CUresult> {
    let hip_stream = as_hip_stream(stream)?;
    hip_call_cuda! { hipStreamGetFlags(hip_stream, flags) };
    Ok(())
}

pub(crate) unsafe fn get_priority(stream: *mut Stream, priority: *mut i32) -> Result<(), CUresult> {
    let hip_stream = as_hip_stream(stream)?;
    hip_call_cuda! { hipStreamGetPriority(hip_stream, priority) };
    Ok(())
}

pub(crate) unsafe fn is_capturing(
    stream: *mut Stream,
    capture_status: *mut hipStreamCaptureStatus,
) -> Result<(), CUresult> {
    let hip_stream = as_hip_stream(stream)?;
    hip_call_cuda! { hipStreamIsCapturing(hip_stream, capture_status) };
    Ok(())
}
