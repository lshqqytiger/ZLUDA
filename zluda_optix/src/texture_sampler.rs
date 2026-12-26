use crate::{
    buffer::{Buffer, BufferData, BufferMetadata},
    context::{self, Context, ContextData},
    hip, null_check, null_unwrap,
    repr_gpu::TrivialHIPAllocator,
    MaybeWeakRefMut, OptixCell, OptixObjectData, TypeTag,
};
use hip_runtime::*;
use optix_types::*;
use std::{
    convert::TryFrom,
    mem, ptr,
    rc::{Rc, Weak},
};

pub(crate) type TextureSampler = *const OptixCell<TextureSamplerData>;

pub(crate) enum TextureArray {
    Single(hipArray_t),
    Mipmapped(hipMipmappedArray_t),
}

impl TextureArray {
    pub(crate) unsafe fn destroy(&self) -> hipError_t {
        match *self {
            Self::Single(array) => hipArrayDestroy(array),
            Self::Mipmapped(array) => hipMipmappedArrayDestroy(array),
        }
    }
}

pub(crate) struct TextureSamplerData {
    pub(crate) context: Weak<OptixCell<ContextData>>,
    pub(crate) index: u32,
    pub(crate) hip_object: hipTextureObject_t,
    wrap_mode: [hipTextureAddressMode; 3],
    normalized_coordinates: bool,
    read_mode: hipTextureReadMode,
    perform_srgb_conversion: bool,
    max_anisotropy: f32,
    mip_level_count: u32,
    array_size: u32,
    minification: RTfiltermode,
    magnification: RTfiltermode,
    mipmapping: RTfiltermode,
    buffer: Option<Weak<OptixCell<BufferData>>>,
}

impl TextureSamplerData {
    fn new(weak_context: Weak<OptixCell<ContextData>>, context: &mut ContextData) -> Self {
        context.texture_counter += 1;
        let index = context.texture_counter;
        Self {
            context: weak_context,
            index,
            hip_object: ptr::null_mut(),
            wrap_mode: [
                hipTextureAddressMode::hipAddressModeWrap,
                hipTextureAddressMode::hipAddressModeWrap,
                hipTextureAddressMode::hipAddressModeWrap,
            ],
            normalized_coordinates: true,
            read_mode: hipTextureReadMode::hipReadModeNormalizedFloat,
            perform_srgb_conversion: false,
            max_anisotropy: 1.0,
            mip_level_count: 0,
            array_size: 0,
            buffer: None,
            minification: RTfiltermode::RT_FILTER_LINEAR,
            magnification: RTfiltermode::RT_FILTER_LINEAR,
            mipmapping: RTfiltermode::RT_FILTER_LINEAR,
        }
    }

    fn register(this: Rc<OptixCell<Self>>, context: &mut ContextData) {
        context.texture_samplers.insert(this);
    }

    unsafe fn create(context: Context) -> Result<TextureSampler, RTresult> {
        context::create_subobject(context, Self::new, Self::register)
    }

    pub(crate) fn buffer_contents_dirty(&self) -> Result<bool, RTresult> {
        let buffer = match &self.buffer {
            Some(buffer) => buffer.upgrade().ok_or(RTresult::RT_ERROR_INVALID_CONTEXT)?,
            None => return Ok(false),
        };
        let buffer = buffer.borrow()?;
        Ok(buffer.contents_dirty)
    }

    pub(crate) unsafe fn create_underlying(
        &mut self,
        allocator: &mut TrivialHIPAllocator,
    ) -> Result<(), RTresult> {
        let buffer = match self.buffer {
            Some(ref buffer) => buffer.upgrade().ok_or(RTresult::RT_ERROR_INVALID_CONTEXT)?,
            None => return Err(RTresult::RT_ERROR_INVALID_CONTEXT),
        };
        let buffer = buffer.borrow()?;
        let levels = buffer.texture_levels(self.normalized_coordinates)?;
        self.create_texture(
            buffer.metadata,
            &levels,
            &mut allocator.texture_arrays,
            &mut allocator.texture_objects,
        )
    }

    unsafe fn create_texture(
        &mut self,
        metadata: BufferMetadata,
        levels: &[(hipDeviceptr_t, BufferMetadata)],
        arrays: &mut Vec<TextureArray>,
        textures: &mut Vec<hipTextureObject_t>,
    ) -> Result<(), RTresult> {
        if levels.is_empty() {
            return Err(RTresult::RT_ERROR_INVALID_VALUE);
        }
        let mut array_desc = HIP_ARRAY3D_DESCRIPTOR {
            Width: metadata.width as usize,
            Height: metadata.height as usize,
            Depth: metadata.depth(),
            Format: metadata.array_format()?,
            NumChannels: metadata.channels()?,
            Flags: 0,
        };
        let use_mipmaps = self.normalized_coordinates && levels.len() > 1;
        let (resource_desc, mipmap) = if use_mipmaps {
            let level_count =
                u32::try_from(levels.len()).map_err(|_| RTresult::RT_ERROR_INVALID_VALUE)?;
            let mut mipmap = ptr::null_mut();
            hip! { hipMipmappedArrayCreate(&mut mipmap, &mut array_desc, level_count), RT_ERROR_UNKNOWN };
            arrays.push(TextureArray::Mipmapped(mipmap));
            (
                HIP_RESOURCE_DESC {
                    resType: HIPresourcetype::HIP_RESOURCE_TYPE_MIPMAPPED_ARRAY,
                    res: HIP_RESOURCE_DESC_st__bindgen_ty_1 {
                        mipmap: HIP_RESOURCE_DESC_st__bindgen_ty_1__bindgen_ty_2 {
                            hMipmappedArray: mipmap,
                        },
                    },
                    flags: 0,
                },
                Some(mipmap),
            )
        } else {
            let mut array = ptr::null_mut();
            hip! { hipArray3DCreate(&mut array, &array_desc), RT_ERROR_UNKNOWN };
            arrays.push(TextureArray::Single(array));
            (
                HIP_RESOURCE_DESC {
                    resType: HIPresourcetype::HIP_RESOURCE_TYPE_ARRAY,
                    res: HIP_RESOURCE_DESC_st__bindgen_ty_1 {
                        array: HIP_RESOURCE_DESC_st__bindgen_ty_1__bindgen_ty_1 { hArray: array },
                    },
                    flags: 0,
                },
                None,
            )
        };
        for (level, (src, metadata)) in levels.iter().enumerate() {
            let array = if let Some(mipmap) = mipmap {
                let mut array = ptr::null_mut();
                hip! { hipMipmappedArrayGetLevel(&mut array, mipmap, level as u32), RT_ERROR_UNKNOWN };
                array
            } else if level == 0 {
                resource_desc.res.array.hArray
            } else {
                break;
            };
            let mut copy = mem::zeroed::<hip_Memcpy2D>();
            copy.srcMemoryType = hipMemoryType::hipMemoryTypeDevice;
            copy.srcDevice = *src;
            copy.srcPitch = (metadata.width * metadata.element_size) as usize;
            copy.dstMemoryType = hipMemoryType::hipMemoryTypeArray;
            copy.dstArray = array;
            copy.WidthInBytes = copy.srcPitch;
            copy.Height = metadata.height.max(1) as usize;
            hip! { hipMemcpyParam2D(&copy), RT_ERROR_UNKNOWN };
        }
        const READ_AS_INTEGER: u32 = 1;
        const NORMALIZED_COORDINATES: u32 = 2;
        const SRGB: u32 = 16;
        let flags = (if self.read_mode == hipTextureReadMode::hipReadModeElementType {
            READ_AS_INTEGER
        } else {
            0
        }) | (if self.normalized_coordinates {
            NORMALIZED_COORDINATES
        } else {
            0
        }) | (if self.perform_srgb_conversion {
            SRGB
        } else {
            0
        });
        let tex_desc = HIP_TEXTURE_DESC {
            addressMode: self.wrap_mode.map(|mode| HIPaddress_mode(mode.0)),
            filterMode: HIPfilter_mode(self.filter_mode().0),
            flags,
            maxAnisotropy: 0,
            mipmapFilterMode: if self.mipmapping == RTfiltermode::RT_FILTER_LINEAR {
                HIPfilter_mode::HIP_TR_FILTER_MODE_LINEAR
            } else {
                HIPfilter_mode::HIP_TR_FILTER_MODE_POINT
            },
            mipmapLevelBias: 0.0,
            minMipmapLevelClamp: 0.0,
            maxMipmapLevelClamp: if use_mipmaps && self.mipmapping != RTfiltermode::RT_FILTER_NONE {
                (levels.len() - 1) as f32
            } else {
                0.0
            },
            borderColor: [0.0; 4],
            reserved: [0; 12],
        };
        let mut hip_texture = ptr::null_mut();
        hip! { hipTexObjectCreate(&mut hip_texture, &resource_desc, &tex_desc, ptr::null()), RT_ERROR_UNKNOWN };
        textures.push(hip_texture);
        self.hip_object = hip_texture;
        Ok(())
    }

    // TODO: this is as good as it gets under CUDA/HIP
    fn filter_mode(&self) -> hipTextureFilterMode {
        if self.magnification == RTfiltermode::RT_FILTER_LINEAR
            || self.minification == RTfiltermode::RT_FILTER_LINEAR
        {
            hipTextureFilterMode::hipFilterModeLinear
        } else {
            hipTextureFilterMode::hipFilterModePoint
        }
    }
}

impl OptixObjectData for TextureSamplerData {
    const TYPE: TypeTag = TypeTag::TextureSampler;

    fn deregister(&mut self, this: &Rc<OptixCell<Self>>) -> Result<(), RTresult> {
        if let Some(context) = self.context.upgrade() {
            let mut context = (*context).borrow_mut()?;
            context.texture_samplers.remove(this);
        }
        Ok(())
    }

    fn context<'a>(&'a mut self) -> crate::MaybeWeakRefMut<'a, ContextData> {
        MaybeWeakRefMut::Weak(&self.context)
    }
}

pub(crate) unsafe fn create(
    context: *const OptixCell<ContextData>,
    texturesampler: *mut TextureSampler,
) -> Result<(), RTresult> {
    null_check(context)?;
    null_check(texturesampler)?;
    *texturesampler = TextureSamplerData::create(context)?;
    Ok(())
}

pub(crate) unsafe fn set_wrap_mode(
    texturesampler: TextureSampler,
    dimension: u32,
    wrap_mode: RTwrapmode,
) -> Result<(), RTresult> {
    if dimension > 2 {
        return Err(RTresult::RT_ERROR_INVALID_VALUE);
    }
    let wrap_mode = to_hip_address_mode(wrap_mode)?;
    let texturesampler = null_unwrap(texturesampler)?;
    let mut texturesampler = texturesampler.borrow_mut()?;
    texturesampler.wrap_mode[dimension as usize] = wrap_mode;
    Ok(())
}

fn to_hip_address_mode(wrap_mode: RTwrapmode) -> Result<hipTextureAddressMode, RTresult> {
    Ok(match wrap_mode {
        RTwrapmode::RT_WRAP_REPEAT => hipTextureAddressMode::hipAddressModeWrap,
        RTwrapmode::RT_WRAP_CLAMP_TO_EDGE => hipTextureAddressMode::hipAddressModeClamp,
        RTwrapmode::RT_WRAP_MIRROR => hipTextureAddressMode::hipAddressModeMirror,
        RTwrapmode::RT_WRAP_CLAMP_TO_BORDER => hipTextureAddressMode::hipAddressModeBorder,
        _ => return Err(RTresult::RT_ERROR_INVALID_VALUE),
    })
}

pub(crate) unsafe fn set_indexing_mode(
    texturesampler: TextureSampler,
    index_mode: RTtextureindexmode,
) -> Result<(), RTresult> {
    let normalized_coordinates = match index_mode {
        RTtextureindexmode::RT_TEXTURE_INDEX_NORMALIZED_COORDINATES => true,
        RTtextureindexmode::RT_TEXTURE_INDEX_ARRAY_INDEX => false,
        _ => return Err(RTresult::RT_ERROR_INVALID_VALUE),
    };
    let texturesampler = null_unwrap(texturesampler)?;
    let mut texturesampler = texturesampler.borrow_mut()?;
    texturesampler.normalized_coordinates = normalized_coordinates;
    Ok(())
}

pub(crate) unsafe fn set_read_mode(
    texturesampler: TextureSampler,
    read_mode: RTtexturereadmode,
) -> Result<(), RTresult> {
    let (read_mode, perform_srgb_conversion) = to_hip_read_mode(read_mode)?;
    let texturesampler = null_unwrap(texturesampler)?;
    let mut texturesampler = texturesampler.borrow_mut()?;
    texturesampler.read_mode = read_mode;
    texturesampler.perform_srgb_conversion = perform_srgb_conversion;
    Ok(())
}

fn to_hip_read_mode(read_mode: RTtexturereadmode) -> Result<(hipTextureReadMode, bool), RTresult> {
    Ok(match read_mode {
        RTtexturereadmode::RT_TEXTURE_READ_ELEMENT_TYPE => {
            (hipTextureReadMode::hipReadModeElementType, false)
        }
        RTtexturereadmode::RT_TEXTURE_READ_NORMALIZED_FLOAT => {
            (hipTextureReadMode::hipReadModeNormalizedFloat, false)
        }
        RTtexturereadmode::RT_TEXTURE_READ_ELEMENT_TYPE_SRGB => {
            (hipTextureReadMode::hipReadModeElementType, true)
        }
        RTtexturereadmode::RT_TEXTURE_READ_NORMALIZED_FLOAT_SRGB => {
            (hipTextureReadMode::hipReadModeNormalizedFloat, true)
        }
        _ => return Err(RTresult::RT_ERROR_INVALID_VALUE),
    })
}

pub(crate) unsafe fn set_max_anisotropy(
    texturesampler: TextureSampler,
    max_anisotropy: f32,
) -> Result<(), RTresult> {
    let texturesampler = null_unwrap(texturesampler)?;
    let mut texturesampler = texturesampler.borrow_mut()?;
    texturesampler.max_anisotropy = max_anisotropy;
    Ok(())
}

pub(crate) unsafe fn set_mip_level_count(
    texturesampler: TextureSampler,
    mip_level_count: u32,
) -> Result<(), RTresult> {
    let texturesampler = null_unwrap(texturesampler)?;
    let mut texturesampler = texturesampler.borrow_mut()?;
    texturesampler.mip_level_count = mip_level_count;
    Ok(())
}

pub(crate) unsafe fn set_array_size(
    texturesampler: TextureSampler,
    array_size: u32,
) -> Result<(), RTresult> {
    let texturesampler = null_unwrap(texturesampler)?;
    let mut texturesampler = texturesampler.borrow_mut()?;
    texturesampler.array_size = array_size;
    Ok(())
}

pub(crate) unsafe fn set_buffer(
    texturesampler: TextureSampler,
    buffer: Buffer,
) -> Result<(), RTresult> {
    let buffer = if buffer == ptr::null() {
        None
    } else {
        Some(OptixCell::clone_weak(buffer))
    };
    let texturesampler = null_unwrap(texturesampler)?;
    let mut texturesampler = texturesampler.borrow_mut()?;
    texturesampler.buffer = buffer;
    Ok(())
}

pub(crate) unsafe fn set_filtering_modes(
    texturesampler: TextureSampler,
    minification: RTfiltermode,
    magnification: RTfiltermode,
    mipmapping: RTfiltermode,
) -> Result<(), RTresult> {
    let texturesampler = null_unwrap(texturesampler)?;
    let mut texturesampler = texturesampler.borrow_mut()?;
    texturesampler.minification = minification;
    texturesampler.magnification = magnification;
    texturesampler.mipmapping = mipmapping;
    Ok(())
}

pub(crate) unsafe fn get_id(
    texturesampler: TextureSampler,
    texture_id: *mut i32,
) -> Result<(), RTresult> {
    let texturesampler = null_unwrap(texturesampler)?;
    let texturesampler = texturesampler.borrow()?;
    *texture_id = texturesampler.index as i32;
    Ok(())
}

pub(crate) unsafe fn get_buffer(
    texturesampler: *const OptixCell<TextureSamplerData>,
    _deprecated0: u32,
    _deprecated1: u32,
    buffer: *mut *const OptixCell<BufferData>,
) -> Result<(), RTresult> {
    null_check(buffer)?;
    let texturesampler = null_unwrap(texturesampler)?;
    let texturesampler = texturesampler.borrow()?;
    match texturesampler.buffer {
        Some(ref weak_buffer) => {
            *buffer = Weak::as_ptr(weak_buffer);
            Ok(())
        }
        None => {
            *buffer = ptr::null_mut();
            Err(RTresult::RT_ERROR_INVALID_VALUE)
        }
    }
}

pub(crate) unsafe fn get_context(
    texturesampler: TextureSampler,
    context: *mut *const OptixCell<ContextData>,
) -> Result<(), RTresult> {
    let texturesampler = null_unwrap(texturesampler)?;
    let texturesampler = texturesampler.borrow()?;
    *context = texturesampler.context.as_ptr();
    Ok(())
}

pub(crate) fn destroy(
    _texturesampler: *const OptixCell<TextureSamplerData>,
) -> Result<(), RTresult> {
    // TODO: implement
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::optix_test;
    use crate::test_common::OptixFns;
    use optix_types::*;
    use std::{mem, ptr};

    optix_test!(default_texture_sampler);

    unsafe fn default_texture_sampler<Optix: OptixFns>(o: Optix) {
        let mut ctx = ptr::null_mut();
        o.rtContextCreate(&mut ctx);
        let mut sampler = ptr::null_mut();
        o.rtTextureSamplerCreate(ctx, &mut sampler);
        let mut array_size = mem::zeroed();
        o.rtTextureSamplerGetArraySize(sampler, &mut array_size);
        let mut buffer = mem::zeroed();
        o.rtTextureSamplerGetBuffer(sampler, 0, 0, &mut buffer);
        let mut minification = mem::zeroed();
        let mut magnification = mem::zeroed();
        let mut mipmapping = mem::zeroed();
        o.rtTextureSamplerGetFilteringModes(
            sampler,
            &mut minification,
            &mut magnification,
            &mut mipmapping,
        );
        let mut index_mode = mem::zeroed();
        o.rtTextureSamplerGetIndexingMode(sampler, &mut index_mode);
        let mut max_aniso = mem::zeroed();
        o.rtTextureSamplerGetMaxAnisotropy(sampler, &mut max_aniso);
        let mut mip_level = mem::zeroed();
        o.rtTextureSamplerGetMipLevelCount(sampler, &mut mip_level);
        let mut read_mode = mem::zeroed();
        o.rtTextureSamplerGetReadMode(sampler, &mut read_mode);
        let mut wrapmode0 = mem::zeroed();
        let mut wrapmode1 = mem::zeroed();
        let mut wrapmode2 = mem::zeroed();
        o.rtTextureSamplerGetWrapMode(sampler, 0, &mut wrapmode0);
        o.rtTextureSamplerGetWrapMode(sampler, 0, &mut wrapmode1);
        o.rtTextureSamplerGetWrapMode(sampler, 0, &mut wrapmode2);
        assert_eq!(array_size, 0);
        assert_eq!(buffer, ptr::null_mut());
        assert_eq!(minification, RTfiltermode::RT_FILTER_LINEAR);
        assert_eq!(magnification, RTfiltermode::RT_FILTER_LINEAR);
        assert_eq!(mipmapping, RTfiltermode::RT_FILTER_LINEAR);
        assert_eq!(
            index_mode,
            RTtextureindexmode::RT_TEXTURE_INDEX_NORMALIZED_COORDINATES
        );
        assert_eq!(max_aniso, 1.0);
        assert_eq!(mip_level, 0);
        assert_eq!(
            read_mode,
            RTtexturereadmode::RT_TEXTURE_READ_NORMALIZED_FLOAT
        );
        assert_eq!(wrapmode0, RTwrapmode::RT_WRAP_REPEAT);
        assert_eq!(wrapmode1, RTwrapmode::RT_WRAP_REPEAT);
        assert_eq!(wrapmode2, RTwrapmode::RT_WRAP_REPEAT);
    }
}
