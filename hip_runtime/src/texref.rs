use crate::*;

#[inline]
pub unsafe fn hipTexRefSetArray(
    tex: *mut textureReference,
    array: hipArray_const_t,
    flags: u32,
) -> hipError_t {
    if array.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let array = unsafe { Array::import(array) };
    let hipTexRefSetArray = unwrap_fn!(HIP_RUNTIME.hipTexRefSetArray);
    unsafe { hipTexRefSetArray(tex, array.ptr, flags) }
}
