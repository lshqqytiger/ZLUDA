use crate::*;

pub(crate) fn get_non_broken_format(format: hipArray_Format) -> (u32, hipArray_Format) {
    match format {
        hipArray_Format::HIP_AD_FORMAT_HALF => (2, hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT16),
        hipArray_Format::HIP_AD_FORMAT_SIGNED_INT16 => {
            (1, hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT16)
        }
        hipArray_Format::HIP_AD_FORMAT_SIGNED_INT8 => {
            (1, hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT8)
        }
        f => (0, f),
    }
}

pub(crate) fn get_broken_format_or_default(
    zluda_flag: u32,
    format: hipArray_Format,
) -> hipArray_Format {
    get_broken_format(zluda_flag, format).unwrap_or(format)
}

pub(crate) fn get_broken_format(
    zluda_flag: u32,
    format: hipArray_Format,
) -> Option<hipArray_Format> {
    Some(match (zluda_flag, format) {
        (2, hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT16) => hipArray_Format::HIP_AD_FORMAT_HALF,
        (1, hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT16) => {
            hipArray_Format::HIP_AD_FORMAT_SIGNED_INT16
        }
        (1, hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT8) => {
            hipArray_Format::HIP_AD_FORMAT_SIGNED_INT8
        }
        (_, _) => return None,
    })
}

pub(crate) fn resource_view_format(
    format: hipArray_Format,
    num_channels: u32,
) -> Result<HIPresourceViewFormat, hipError_t> {
    Ok(match (format, num_channels) {
        (hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT8, 1) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_UINT_1X8
        }
        (hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT8, 2) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_UINT_2X8
        }
        (hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT8, 4) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_UINT_4X8
        }
        (hipArray_Format::HIP_AD_FORMAT_SIGNED_INT8, 1) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_SINT_1X8
        }
        (hipArray_Format::HIP_AD_FORMAT_SIGNED_INT8, 2) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_SINT_2X8
        }
        (hipArray_Format::HIP_AD_FORMAT_SIGNED_INT8, 4) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_SINT_4X8
        }
        (hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT16, 1) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_UINT_1X16
        }
        (hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT16, 2) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_UINT_2X16
        }
        (hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT16, 4) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_UINT_4X16
        }
        (hipArray_Format::HIP_AD_FORMAT_SIGNED_INT16, 1) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_SINT_1X16
        }
        (hipArray_Format::HIP_AD_FORMAT_SIGNED_INT16, 2) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_SINT_2X16
        }
        (hipArray_Format::HIP_AD_FORMAT_SIGNED_INT16, 4) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_SINT_4X16
        }
        (hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT32, 1) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_UINT_1X32
        }
        (hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT32, 2) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_UINT_2X32
        }
        (hipArray_Format::HIP_AD_FORMAT_UNSIGNED_INT32, 4) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_UINT_4X32
        }
        (hipArray_Format::HIP_AD_FORMAT_SIGNED_INT32, 1) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_SINT_1X32
        }
        (hipArray_Format::HIP_AD_FORMAT_SIGNED_INT32, 2) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_SINT_2X32
        }
        (hipArray_Format::HIP_AD_FORMAT_SIGNED_INT32, 4) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_SINT_4X32
        }
        (hipArray_Format::HIP_AD_FORMAT_HALF, 1) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_FLOAT_1X16
        }
        (hipArray_Format::HIP_AD_FORMAT_HALF, 2) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_FLOAT_2X16
        }
        (hipArray_Format::HIP_AD_FORMAT_HALF, 4) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_FLOAT_4X16
        }
        (hipArray_Format::HIP_AD_FORMAT_FLOAT, 1) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_FLOAT_1X32
        }
        (hipArray_Format::HIP_AD_FORMAT_FLOAT, 2) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_FLOAT_2X32
        }
        (hipArray_Format::HIP_AD_FORMAT_FLOAT, 4) => {
            HIPresourceViewFormat::HIP_RES_VIEW_FORMAT_FLOAT_4X32
        }
        _ => return Err(hipError_t::hipErrorNotSupported),
    })
}
