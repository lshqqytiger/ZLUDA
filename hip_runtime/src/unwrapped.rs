// Sometimes we need to call the unwrapped HIP functions directly
// TODO: remove such needs
use crate::*;

#[inline]
pub unsafe fn hipGetTextureObjectResourceDesc(
    pResDesc: *mut hipResourceDesc,
    textureObject: hipTextureObject_t,
) -> hipError_t {
    let hipGetTextureObjectResourceDesc = unwrap_fn!(HIP_RUNTIME.hipGetTextureObjectResourceDesc);
    unsafe { hipGetTextureObjectResourceDesc(pResDesc, textureObject) }
}

#[inline]
pub unsafe fn hipTexRefSetArray(
    tex: *mut textureReference,
    array: hipArray_const_t,
    flags: u32,
) -> hipError_t {
    let hipTexRefSetArray = unwrap_fn!(HIP_RUNTIME.hipTexRefSetArray);
    unsafe { hipTexRefSetArray(tex, array, flags) }
}
