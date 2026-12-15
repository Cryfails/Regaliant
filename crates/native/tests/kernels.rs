//! The executor's own kernels validate (the Khronos validator, Vulkan 1.2).

use spirv_tools::val::Validator;

#[test]
fn the_texel_scatter_validates() {
    let v = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
    if let Err(e) = v.validate(rdna::kernels::texel_scatter(), None) {
        panic!("the texel scatter: {e}");
    }
}
