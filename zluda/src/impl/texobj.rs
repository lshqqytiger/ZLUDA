use crate::{hip_call_cuda, r#impl::hipfix};
use cuda_types::*;
use hip_runtime::*;
use rustc_hash::FxHashSet;
use std::{mem, sync};

#[repr(C)]
#[derive(PartialEq, Eq, Hash)]
pub(crate) struct TextureObject(hipTextureObject_t);

unsafe impl Send for TextureObject {}

static POOL: sync::LazyLock<sync::Mutex<FxHashSet<TextureObject>>> =
    sync::LazyLock::new(|| sync::Mutex::new(FxHashSet::default()));

pub(crate) unsafe fn create(
    p_tex_object: *mut hipTextureObject_t,
    p_res_desc: *const CUDA_RESOURCE_DESC,
    p_tex_desc: *const HIP_TEXTURE_DESC,
    p_res_view_desc: *const HIP_RESOURCE_VIEW_DESC,
) -> Result<(), CUresult> {
    if p_res_desc.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let res_desc = *p_res_desc;
    let res_desc = if res_desc.resType == CUresourcetype::CU_RESOURCE_TYPE_ARRAY {
        let array = hipfix::array::get(res_desc.res.array.hArray);
        HIP_RESOURCE_DESC {
            resType: HIPresourcetype::HIP_RESOURCE_TYPE_ARRAY,
            res: HIP_RESOURCE_DESC_st__bindgen_ty_1 {
                array: HIP_RESOURCE_DESC_st__bindgen_ty_1__bindgen_ty_1 { hArray: array },
            },
            flags: res_desc.flags,
        }
    } else {
        mem::transmute(res_desc)
    };
    hip_call_cuda!(hipTexObjectCreate(
        p_tex_object,
        &res_desc,
        p_tex_desc,
        p_res_view_desc,
    ));
    let pool = &mut *POOL.lock().unwrap();
    pool.insert(TextureObject(*p_tex_object));
    Ok(())
}

// cuTexObjectDestroy() returns CUDA_SUCCESS when it is called
// multiple times with the same texture object while calling
// hipTexObjectDestroy() with invalid texture object is not allowed
// and leads to double free.
pub(crate) unsafe fn destroy(tex_object: hipTextureObject_t) -> Result<(), CUresult> {
    let pool = &mut *POOL.lock().unwrap();
    let tex_object = TextureObject(tex_object);
    if pool.contains(&tex_object) {
        pool.remove(&tex_object);
    }
    Ok(())
}
