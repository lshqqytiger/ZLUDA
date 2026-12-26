#[allow(warnings)]
mod cusolver;

pub use cusolver::*;

#[cfg(debug_assertions)]
pub(crate) fn unsupported() -> cusolverStatus_t {
    unimplemented!()
}

#[cfg(not(debug_assertions))]
pub(crate) fn unsupported() -> cusolverStatus_t {
    cusolverStatus_t::CUSOLVER_STATUS_NOT_SUPPORTED
}
