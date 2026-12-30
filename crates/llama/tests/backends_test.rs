use std::ffi::{CStr, c_char, c_void};
use std::ptr;

unsafe extern "C" {
    fn llama_backend_init();
    fn llama_backend_free();
    fn llama_supports_gpu_offload() -> bool;
    fn ggml_commit() -> *const c_char;
    fn ggml_backend_reg_count() -> usize;
    fn ggml_backend_reg_by_name(name: *const c_char) -> *mut c_void;
    fn ggml_backend_reg_dev_count(reg: *mut c_void) -> usize;
    fn ggml_backend_reg_dev_get(reg: *mut c_void, index: usize) -> *mut c_void;
    fn ggml_backend_dev_init(device: *mut c_void, params: *const c_char) -> *mut c_void;
    fn ggml_backend_free(backend: *mut c_void);
}

#[test]
fn generated_files_match_pinned_commit() {
    // SAFETY: ggml_commit returns a static C string.
    let commit = unsafe { CStr::from_ptr(ggml_commit()) }.to_str().unwrap();
    let pin = format!("LLAMA_COMMIT = \"{commit}\"");
    assert!(
        include_str!(env!("MODULE_BAZEL")).contains(&pin),
        "built from {commit}, which MODULE.bazel doesn't pin; run `bazelisk run //crates/xtask -- update-llama`"
    );
}

#[test]
fn native_backends() {
    // SAFETY: llama.cpp owns process-wide state, so every device handle stays inside one
    // init/free pair. Names are C strings, and handles are checked for null before use.
    unsafe {
        let backends: &[&CStr] = if cfg!(feature = "metal") {
            &[c"CPU", c"MTL"]
        } else if cfg!(feature = "cuda") {
            &[c"CPU", c"CUDA"]
        } else {
            &[c"CPU"]
        };

        llama_backend_init();
        assert_eq!(ggml_backend_reg_count(), backends.len());
        assert_eq!(llama_supports_gpu_offload(), backends.len() > 1);
        for name in backends {
            let reg = ggml_backend_reg_by_name(name.as_ptr());
            assert!(!reg.is_null(), "missing registry {name:?}");
            assert!(ggml_backend_reg_dev_count(reg) > 0, "no {name:?} devices");
            let device = ggml_backend_reg_dev_get(reg, 0);
            assert!(!device.is_null());
            let backend = ggml_backend_dev_init(device, ptr::null());
            assert!(!backend.is_null(), "could not initialize {name:?}");
            ggml_backend_free(backend);
        }
        llama_backend_free();
    }
}
