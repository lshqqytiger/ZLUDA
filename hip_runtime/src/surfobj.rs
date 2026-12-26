use crate::*;

#[inline]
pub unsafe fn hipCreateSurfaceObject(
    pSurfObject: *mut hipSurfaceObject_t,
    pResDesc: *const hipResourceDesc,
) -> hipError_t {
    if pResDesc.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    let hipCreateSurfaceObject = unwrap_fn!(HIP_RUNTIME.hipCreateSurfaceObject);
    let mut res_desc = unsafe { *pResDesc };
    if res_desc.resType == hipResourceType::hipResourceTypeArray {
        if unsafe { res_desc.res.array }.array.is_null() {
            return hipError_t::hipErrorInvalidValue;
        }
        let array = unsafe { Array::import(res_desc.res.array.array) };
        res_desc.res.array.array = array.ptr;
        return unsafe { hipCreateSurfaceObject(pSurfObject, &res_desc) };
    }
    unsafe { hipCreateSurfaceObject(pSurfObject, pResDesc) }
}
