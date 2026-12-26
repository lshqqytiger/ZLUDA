use crate::*;

#[inline]
pub unsafe fn hipTexObjectCreate(
    p_tex_object: *mut hipTextureObject_t,
    p_res_desc: *const HIP_RESOURCE_DESC,
    p_tex_desc: *const HIP_TEXTURE_DESC,
    p_res_view_desc: *const HIP_RESOURCE_VIEW_DESC,
) -> hipError_t {
    if p_res_desc.is_null() {
        return hipError_t::hipErrorInvalidValue;
    }
    fn hipTexObjectCreate(
        p_tex_object: *mut hipTextureObject_t,
        p_res_desc: *const HIP_RESOURCE_DESC,
        p_tex_desc: *const HIP_TEXTURE_DESC,
        p_res_view_desc: *const HIP_RESOURCE_VIEW_DESC,
    ) -> Result<(), hipError_t> {
        let hipTexObjectCreate = unwrap_fn!(HIP_RUNTIME.hipTexObjectCreate);
        let mut res_desc = unsafe { *p_res_desc };
        if res_desc.resType == HIPresourcetype::HIP_RESOURCE_TYPE_ARRAY {
            if unsafe { res_desc.res.array }.hArray.is_null() {
                return Err(hipError_t::hipErrorInvalidValue);
            }
            let array = unsafe { Array::import(res_desc.res.array.hArray) };
            res_desc.res.array.hArray = array.ptr;
            if let Compatibility::Legacy {} = HIP_RUNTIME.compatibility {
                let mut hip_array_desc = unsafe { mem::zeroed() };
                let hipArray3DGetDescriptor = unwrap_fn!(HIP_RUNTIME.hipArray3DGetDescriptor);
                hip_call!(hipArray3DGetDescriptor(&mut hip_array_desc, array.ptr));
                if let Some(format) =
                    legacy::array::get_broken_format(array.zluda_flag, hip_array_desc.Format)
                {
                    if p_res_view_desc.is_null() {
                        let res_desc_view = HIP_RESOURCE_VIEW_DESC {
                            format: legacy::array::resource_view_format(
                                format,
                                hip_array_desc.NumChannels,
                            )?,
                            width: hip_array_desc.Width,
                            height: if array.mipmap_zero_height {
                                // HIP returns 1 here for no good reason
                                0
                            } else {
                                hip_array_desc.Height
                            },
                            depth: if array.mipmap_zero_depth {
                                // HIP returns 1 here for no good reason
                                0
                            } else {
                                hip_array_desc.Depth
                            },
                            firstMipmapLevel: 0,
                            lastMipmapLevel: 0,
                            firstLayer: 0,
                            lastLayer: 0,
                            reserved: unsafe { mem::zeroed() },
                        };
                        return unsafe {
                            hipTexObjectCreate(p_tex_object, &res_desc, p_tex_desc, &res_desc_view)
                        }
                        .into();
                    } else {
                        return Err(hipError_t::hipErrorNotSupported);
                    }
                }
                return unsafe {
                    hipTexObjectCreate(p_tex_object, &res_desc, p_tex_desc, p_res_view_desc)
                }
                .into();
            }
        } else if res_desc.resType == HIPresourcetype::HIP_RESOURCE_TYPE_MIPMAPPED_ARRAY {
            if unsafe { res_desc.res.mipmap }.hMipmappedArray.is_null() {
                return Err(hipError_t::hipErrorInvalidValue);
            }
            let array = unsafe { MipmappedArray::import(res_desc.res.mipmap.hMipmappedArray) };
            res_desc.res.mipmap.hMipmappedArray = array.ptr;
            if let Compatibility::Legacy {} = HIP_RUNTIME.compatibility {
                let array_st = &unsafe { *array.ptr };
                if let Some(format) =
                    legacy::array::get_broken_format(array.zluda_flag, array_st.format)
                {
                    if p_res_view_desc.is_null() {
                        let res_desc_view = HIP_RESOURCE_VIEW_DESC {
                            format: legacy::array::resource_view_format(
                                format,
                                array_st.num_channels,
                            )?,
                            width: array_st.width as usize,
                            height: array_st.height as usize,
                            depth: array_st.depth as usize,
                            firstMipmapLevel: array_st.min_mipmap_level,
                            lastMipmapLevel: array_st.max_mipmap_level,
                            firstLayer: 0,
                            lastLayer: 0,
                            reserved: unsafe { mem::zeroed() },
                        };
                        return unsafe {
                            hipTexObjectCreate(p_tex_object, &res_desc, p_tex_desc, &res_desc_view)
                        }
                        .into();
                    } else {
                        return Err(hipError_t::hipErrorNotSupported);
                    }
                }
                return unsafe {
                    hipTexObjectCreate(p_tex_object, &res_desc, p_tex_desc, p_res_view_desc)
                }
                .into();
            }
        }
        unsafe { hipTexObjectCreate(p_tex_object, &res_desc, p_tex_desc, p_res_view_desc) }.into()
    }
    hipTexObjectCreate(p_tex_object, p_res_desc, p_tex_desc, p_res_view_desc).into()
}
